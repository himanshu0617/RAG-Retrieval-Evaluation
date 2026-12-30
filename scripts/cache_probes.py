#!/usr/bin/env python
"""Build and evaluate the semantic cache probe set (spec Section 10, M9).

    uv run python scripts/cache_probes.py build     # writes evalset/cache_probes.json
    uv run python scripts/cache_probes.py evaluate  # threshold sweep + report

The two halves of the probe set are built by deliberately different means.

*Near-misses are constructed, not drafted.* A near-miss must genuinely have a
different answer, and asking a model to invent one leaves that property
unverified -- if it drifts and produces a true paraphrase, the pair silently
becomes a test the cache is supposed to fail but should actually pass, and the
false-hit rate is corrupted in the direction that flatters us. Swapping the
fiscal year or the carrier in a question about a 3-carrier x 5-year corpus
changes the answer by construction, with nothing left to trust.

*Paraphrases are drafted, then checked.* Genuine rewording is what models are
good at, but a "paraphrase" that quietly changes the year is a near-miss
wearing the wrong label, so every draft is verified to preserve the carrier and
the year before it enters the set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.env import load_dotenv  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402
from src.service.cache import (  # noqa: E402
    ProbePair,
    evaluate_threshold,
    make_scope_key,
)

PROBES_PATH = REPO_ROOT / "evalset" / "cache_probes.json"
CANDIDATES_PATH = REPO_ROOT / "evalset" / "candidates.json"

CARRIERS = {
    "alk": ["Alaska Air Group", "Alaska"],
    "jblu": ["JetBlue Airways", "JetBlue"],
    "algt": ["Allegiant Travel", "Allegiant"],
}
YEARS = ["2019", "2020", "2021", "2022", "2023"]

PARAPHRASE_PROMPT = """Reword this question so it means exactly the same thing.

Rules:
- Keep the company name and the year EXACTLY as written.
- Change the sentence structure and wording, not the meaning.
- Do not make it longer or add detail that was not there.
- Reply with the reworded question only, no preamble.

Question: {question}

Reworded:"""


def _years_in(text: str) -> set[str]:
    return set(re.findall(r"\b(20\d{2})\b", text))


def _carriers_in(text: str) -> set[str]:
    low = text.lower()
    return {key for key, names in CARRIERS.items() if any(n.lower() in low for n in names)}


def make_year_swap(question: str) -> ProbePair | None:
    """Same question, different fiscal year -- different answer by construction."""
    years = _years_in(question)
    if len(years) != 1:
        return None  # ambiguous or yearless; skip rather than guess
    year = years.pop()
    other = next(y for y in YEARS if y != year)
    return ProbePair(
        a=question,
        b=question.replace(year, other),
        should_hit=False,
        kind="year_swap",
        note=f"{year} -> {other}",
    )


def make_carrier_swap(question: str) -> ProbePair | None:
    """Same question, different airline -- different answer by construction."""
    found = _carriers_in(question)
    if len(found) != 1:
        return None
    key = found.pop()
    other = next(k for k in CARRIERS if k != key)
    swapped = question
    for name in sorted(CARRIERS[key], key=len, reverse=True):
        pattern = re.compile(re.escape(name), re.IGNORECASE)
        if pattern.search(swapped):
            swapped = pattern.sub(CARRIERS[other][0], swapped, count=1)
            break
    if swapped == question:
        return None
    return ProbePair(
        a=question,
        b=swapped,
        should_hit=False,
        kind="carrier_swap",
        note=f"{key} -> {other}",
    )


def make_same_scope_pairs(questions: list[str], limit: int) -> list[ProbePair]:
    """Different questions about the SAME carrier and year.

    This is the category an entity gate cannot catch, and therefore the one
    that decides whether the gated cache is actually safe. Without it the
    probe set only contains near-misses the gate was designed to block, and
    the resulting 0% false-hit rate measures the construction rather than the
    cache. These pairs are what force the cosine threshold to still do work.
    """
    buckets: dict[tuple, list[str]] = {}
    for q in questions:
        years, carriers = _years_in(q), _carriers_in(q)
        if len(years) == 1 and len(carriers) == 1:
            buckets.setdefault((frozenset(years), frozenset(carriers)), []).append(q)

    pairs: list[ProbePair] = []
    for (years, carriers), group in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        for i in range(0, len(group) - 1, 2):
            if len(pairs) >= limit:
                return pairs
            a, b = group[i], group[i + 1]
            if a.strip().lower() == b.strip().lower():
                continue
            pairs.append(
                ProbePair(
                    a=a,
                    b=b,
                    should_hit=False,
                    kind="same_scope_different_question",
                    note=f"both {sorted(carriers)} {sorted(years)}, different questions",
                )
            )
    return pairs


def paraphrase_preserves_facts(original: str, reworded: str) -> bool:
    """A 'paraphrase' that moved the year or the carrier is a near-miss."""
    return (
        _years_in(original) == _years_in(reworded)
        and _carriers_in(original) == _carriers_in(reworded)
        and reworded.strip().lower() != original.strip().lower()
    )


def load_source_questions() -> list[str]:
    raw = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("candidates", raw)
    return [
        c["question"]
        for c in items
        if c.get("status") != "rejected" and c.get("question")
    ]


def cmd_build(args) -> int:
    configure_logging(fmt="console")
    load_dotenv()
    base = load_base()
    questions = load_source_questions()
    print(f"{len(questions)} source questions available")

    # --- near-misses: constructed, verifiable, no model involved -----------
    near: list[ProbePair] = []
    seen: set[str] = set()

    # Half the near-misses stress the gate directly (swapped entities); the
    # other half stress what the gate cannot see (same entities, different
    # question). A probe set containing only the first kind would report a
    # false-hit rate that measures the construction, not the cache.
    swap_budget = args.near_misses // 2
    for q in questions:
        for maker in (make_year_swap, make_carrier_swap):
            if len(near) >= swap_budget:
                break
            pair = maker(q)
            if pair and pair.a not in seen and pair.a != pair.b:
                near.append(pair)
                seen.add(pair.a)

    for pair in make_same_scope_pairs(
        [q for q in questions if q not in seen], args.near_misses - len(near)
    ):
        near.append(pair)
        seen.add(pair.a)
        seen.add(pair.b)
    print(f"near-misses constructed : {len(near)}")
    kinds: dict[str, int] = {}
    for p in near:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    print(f"  by kind: {kinds}")

    # --- paraphrases: drafted, then checked -------------------------------
    from src.generate.client import GeminiClient

    client = GeminiClient(base.generator)
    para: list[ProbePair] = []
    rejected = 0
    pool = [q for q in questions if q not in seen]
    for q in pool:
        if len(para) >= args.paraphrases:
            break
        reply = client.generate(PARAPHRASE_PROMPT.format(question=q)).strip().strip('"')
        if paraphrase_preserves_facts(q, reply):
            para.append(ProbePair(a=q, b=reply, should_hit=True, kind="paraphrase"))
            print(f"  [{len(para):>2}/{args.paraphrases}] ok")
        else:
            rejected += 1
            print(f"  rejected (changed a fact or identical): {reply[:60]!r}")
    print(f"paraphrases kept        : {len(para)}  (rejected {rejected})")

    pairs = near + para
    PROBES_PATH.write_text(
        json.dumps(
            {
                "note": (
                    "Semantic cache probe set. Near-misses are constructed by swapping "
                    "the fiscal year or carrier, so they differ by construction. "
                    "Paraphrases are model-drafted and verified to preserve year and "
                    "carrier. This is not the retrieval eval set."
                ),
                "generator": {"model_id": base.generator.model_id},
                "pairs": [vars(p) for p in pairs],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {PROBES_PATH.relative_to(REPO_ROOT)}: {len(pairs)} pairs")
    print(f"usage: {client.usage.as_dict()}")
    print("\nNext: uv run python scripts/cache_probes.py evaluate")
    return 0


def load_pairs() -> list[ProbePair]:
    raw = json.loads(PROBES_PATH.read_text(encoding="utf-8"))
    return [ProbePair(**p) for p in raw["pairs"]]


def cmd_evaluate(args) -> int:
    configure_logging(fmt="console")
    base = load_base()
    if not PROBES_PATH.exists():
        print(
            f"{PROBES_PATH} not found. Build it first:\n"
            "    uv run python scripts/cache_probes.py build",
            file=sys.stderr,
        )
        return 1

    pairs = load_pairs()
    print(f"{len(pairs)} probe pairs "
          f"({sum(p.should_hit for p in pairs)} paraphrase, "
          f"{sum(not p.should_hit for p in pairs)} near-miss)\n")

    embedder = DenseEmbedder(base.embedding)
    texts = sorted({p.a for p in pairs} | {p.b for p in pairs})
    # The cache sits in front of the query path, so probes are embedded with
    # the query prefix -- the same encoding a real lookup would use.
    matrix = embedder.encode_queries(texts)
    vectors = dict(zip(texts, matrix, strict=True))

    thresholds = [round(x / 100, 2) for x in range(70, 100)]
    key_fn = make_scope_key(CARRIERS)

    rows = [evaluate_threshold(pairs, vectors, t) for t in thresholds]
    gated = [evaluate_threshold(pairs, vectors, t, key_fn=key_fn) for t in thresholds]

    print(f"{'':>7} {'--- naive ---':^21} {'--- entity-gated ---':^21}")
    print(f"{'thresh':>7} {'hit':>9} {'false-hit':>10} {'hit':>9} {'false-hit':>10} {'spec':>6}")
    print("-" * 60)
    for r, g in zip(rows, gated, strict=True):
        mark = "ok" if g.within_spec else "LOOSE"
        print(
            f"{r.threshold:>7.2f} {r.hit_rate:>9.2%} {r.false_hit_rate:>10.2%} "
            f"{g.hit_rate:>9.2%} {g.false_hit_rate:>10.2%} {mark:>6}"
        )

    # The shipped threshold: highest hit rate among settings that keep the
    # false-hit rate inside spec. Chosen by rule rather than by eye, so the
    # README can state how it was picked.
    # Pick the MIDDLE of the contiguous band that achieves the best hit rate
    # inside spec, not its edge. The edges sit a hundredth away from either a
    # false hit or a missed paraphrase; the midpoint maximises margin on both
    # sides, which is what a shipped threshold should do.
    viable = [r for r in gated if r.within_spec]
    best = None
    if viable:
        top = max(r.hit_rate for r in viable)
        band = [r for r in viable if r.hit_rate == top]
        best = band[len(band) // 2]
    naive_viable = [r for r in rows if r.within_spec]
    naive_best = (
        max(naive_viable, key=lambda r: (r.hit_rate, -r.threshold)) if naive_viable else None
    )

    out = {
        "pairs": len(pairs),
        "sweep_naive": [r.as_dict() for r in rows],
        "sweep_entity_gated": [r.as_dict() for r in gated],
        "recommended": (best.as_dict() if best else None),
        "best_naive_within_spec": (naive_best.as_dict() if naive_best else None),
        "gate": (
            "exact match on (fiscal years, carriers) mentioned in the question, applied "
            "before cosine similarity"
        ),
        "selection_rule": (
            "midpoint of the contiguous threshold band achieving the highest paraphrase "
            "hit rate with false-hit rate <= 2% (spec Section 10); the midpoint rather "
            "than an edge, to keep margin against both false hits and missed paraphrases"
        ),
        "score_separation": {
            "paraphrase": rows[0].scores["paraphrase"],
            "near_miss": rows[0].scores["near_miss"],
        },
    }
    dest = REPO_ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print()
    if naive_best is None or naive_best.hit_rate == 0.0:
        print("NAIVE CACHE: no threshold gives a usable hit rate inside the 2% false-hit")
        print("bar. Cosine similarity cannot separate a paraphrase from a year swap on")
        print("this corpus -- the near-miss scores are HIGHER than the paraphrase scores.")
    if best is None:
        print("ENTITY-GATED CACHE: still outside spec. Do not ship a cache here.")
    else:
        print(f"ENTITY-GATED, threshold {best.threshold:.2f}: "
              f"hit rate {best.hit_rate:.1%}, false-hit rate {best.false_hit_rate:.1%}")
    print(f"Wrote {dest.relative_to(REPO_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="construct the probe set")
    b.add_argument("--near-misses", type=int, default=20)
    b.add_argument("--paraphrases", type=int, default=20)

    e = sub.add_parser("evaluate", help="sweep the threshold and report")
    e.add_argument("--out", default="tuning/cache_probe_report.json")

    args = parser.parse_args()
    return {"build": cmd_build, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
