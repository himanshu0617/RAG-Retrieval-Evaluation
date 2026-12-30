#!/usr/bin/env python
"""Guided eval-set builder (spec M4 / Section 8).

    uv run python scripts/buildset.py draft --n 90   # sample + draft + leakage check
    uv run python scripts/buildset.py review          # human approve/rewrite/reject
    uv run python scripts/buildset.py freeze          # write eval_set_v1.jsonl + split.json
    uv run python scripts/buildset.py check           # leakage + BM25 difficulty check

Drafting is resumable: candidates are saved after every item, so a rate limit
part-way through costs time rather than work.

The human review step is not optional. An eval set nobody vetted is an eval set
that measures whatever the drafting model happened to do.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.buildset.drafting import draft as draft_one  # noqa: E402
from src.buildset.validate import validate  # noqa: E402
from src.buildset.wizard import (  # noqa: E402
    BM25_DIFFICULTY_THRESHOLD,
    LEAKAGE_THRESHOLD,
    Candidate,
    build_candidate,
    leakage_score,
    load_candidates,
    make_split,
    pick_near_duplicate,
    plan_counts,
    save_candidates,
    stratified_sample,
)
from src.config import load_base  # noqa: E402
from src.env import load_dotenv  # noqa: E402
from src.eval.dataset import load_eval_set  # noqa: E402
from src.generate.client import GeminiClient  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.sparse import BM25Index  # noqa: E402
from src.index.store import build_store  # noqa: E402
from src.ingest.pipeline import build_chunks, load_texts  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402

CANDIDATES_PATH = REPO_ROOT / "evalset" / "candidates.json"

SINGLE_PASSAGE = {"lookup", "paraphrase", "negation"}


def _draft(args) -> int:
    load_dotenv()
    base = load_base()

    chunks = build_chunks(base)
    texts = load_texts(base)
    if not chunks:
        print("No chunks. Run `uv run python scripts/ingest.py render` first.", file=sys.stderr)
        return 1

    counts = plan_counts(args.n)
    print(f"\nTarget mix for {args.n} candidates:")
    for qtype, count in counts.items():
        print(f"  {qtype:<16} {count}")

    # Enough passages for every type, plus slack for drafts that fail to parse
    # or whose quote cannot be located.
    needed = sum(counts.values()) + counts["multi_passage"] + 20
    passages = stratified_sample(chunks, texts, needed, seed=args.seed)
    print(
        f"\nSampled {len(passages)} passages across {len({p.doc_id for p in passages})} documents"
    )

    client = GeminiClient(base.generator)
    embedder = DenseEmbedder(base.embedding)
    store = build_store(base.store, REPO_ROOT)

    existing = [] if args.overwrite else load_candidates(CANDIDATES_PATH)
    if existing:
        print(f"\nResuming: {len(existing)} candidate(s) already drafted.")

    candidates: list[Candidate] = list(existing)
    already = Counter(c.type for c in candidates)
    spent = {cid for c in candidates for cid in c.source_chunk_ids}
    # Drop passages already spent, so a resumed run does not redraft the same
    # source material into a near-duplicate question.
    passages = [p for p in passages if p.chunk_id not in spent]
    if spent:
        print(f"Skipping {len(spent)} passage(s) already used.")

    cursor = 0
    seq = max((int(c.candidate_id.split("-")[1]) for c in candidates), default=0)
    failures = 0

    print("\nDrafting...")
    for qtype, wanted in counts.items():
        made = already.get(qtype, 0)
        if made >= wanted:
            continue
        while made < wanted and cursor < len(passages):
            passage = passages[cursor]
            cursor += 1
            seq += 1
            cand_id = f"c-{seq:03d}"

            try:
                if qtype in SINGLE_PASSAGE:
                    drafted = draft_one(client, qtype, doc_id=passage.doc_id, passage=passage.text)
                    used, distractor = [passage], None

                elif qtype == "unanswerable":
                    drafted = draft_one(client, qtype, passage=passage.text)
                    used, distractor = [], None

                elif qtype == "multi_passage":
                    partner = next(
                        (
                            p
                            for p in passages[cursor:]
                            if p.doc_id == passage.doc_id and p.chunk_id != passage.chunk_id
                        ),
                        None,
                    )
                    if partner is None:
                        continue
                    drafted = draft_one(
                        client,
                        qtype,
                        doc_id_a=passage.doc_id,
                        passage_a=passage.text,
                        doc_id_b=partner.doc_id,
                        passage_b=partner.text,
                    )
                    used, distractor = [passage, partner], None

                else:  # disambiguation
                    neighbours = [
                        s.chunk
                        for s in store.search(embedder.encode_passages([passage.text])[0], 15)
                    ]
                    near = pick_near_duplicate(passage, neighbours)
                    if near is None:
                        continue
                    drafted = draft_one(
                        client,
                        qtype,
                        doc_id=passage.doc_id,
                        passage=passage.text,
                        distractor_doc_id=near.doc_id,
                        distractor=near.text,
                    )
                    used, distractor = [passage], near

                if drafted is None:
                    failures += 1
                    continue

                candidate = build_candidate(
                    cand_id, qtype, drafted, used, texts, distractor=distractor
                )
                if candidate is None:
                    failures += 1
                    continue

                candidates.append(candidate)
                save_candidates(CANDIDATES_PATH, candidates)  # resumable
                made += 1
                flag = "  LEAKAGE" if candidate.flagged_for_leakage else ""
                print(
                    f"  [{len(candidates):>3}/{args.n}] {qtype:<15} "
                    f"leak={candidate.leakage:.2f}{flag}  {candidate.question[:62]}"
                )
                time.sleep(args.delay)

            except Exception as exc:  # noqa: BLE001 -- keep drafting past one bad item
                failures += 1
                print(f"  [{cand_id}] {qtype} failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    flagged = sum(c.flagged_for_leakage for c in candidates)
    print(f"\nDrafted {len(candidates)} candidates ({failures} failures)")
    print(f"  flagged for leakage (>{LEAKAGE_THRESHOLD}): {flagged}")
    print(f"  usage: {client.usage.as_dict()}")
    print(f"\nSaved to {CANDIDATES_PATH.relative_to(REPO_ROOT)}")
    print("Next: uv run python scripts/buildset.py review")
    return 0


def _validate(args) -> int:
    """Automated pre-screen, then queue a human spot-check.

    Does not replace human review. Drafting and validation share a model, so a
    passage misread when writing the question is misread the same way when
    checking it. This clears mechanical failures so human attention goes where
    judgement matters -- and it marks exactly which items a human saw, so the
    README can state that honestly rather than implying all of them were vetted.
    """
    import random

    load_dotenv()
    base = load_base()
    texts = load_texts(base)
    candidates = load_candidates(CANDIDATES_PATH)
    if not candidates:
        print("No candidates. Run `buildset draft` first.", file=sys.stderr)
        return 1

    client = GeminiClient(base.generator)
    verdicts = {}

    # A human decision outranks the automated pass and is never overwritten.
    # "auto_ok" and "pending" are machine states; "approved" and "rejected"
    # mean a person looked at the item.
    # "unsure" belongs here too: a human saying they could not adjudicate an
    # item is a decision, and letting an automated pass overwrite it with a
    # confident verdict would erase the one signal that tells us how far to
    # trust the pre-screen.
    human_decided = {
        c.candidate_id for c in candidates if c.status in {"approved", "rejected", "unsure"}
    }
    todo = [c for c in candidates if c.candidate_id not in human_decided]
    if human_decided:
        print(f"\nPreserving {len(human_decided)} human decision(s); not revalidating them.")

    print(f"\nValidating {len(todo)} candidates...\n")
    for i, cand in enumerate(todo, start=1):
        gold = " ".join(texts[s["doc_id"]][s["start"] : s["end"]] for s in cand.gold_spans)
        try:
            v = validate(client, cand, gold, skip_llm=args.no_llm)
        except Exception as exc:  # noqa: BLE001 -- one bad item must not stop the pass
            print(
                f"  {cand.candidate_id} check failed: {type(exc).__name__}: {exc}", file=sys.stderr
            )
            continue
        verdicts[cand.candidate_id] = v

        if v.auto_reject:
            cand.status = "rejected"
            cand.note = "auto: " + "; ".join(v.problems)
            mark = "REJECT"
        elif v.needs_human:
            cand.status = "pending"
            cand.note = "flagged: " + "; ".join(v.warnings)
            mark = "flag  "
        else:
            cand.status = "auto_ok"
            cand.note = ""
            mark = "ok    "

        print(f"  [{i:>3}/{len(todo)}] {mark} {cand.candidate_id} {cand.question[:58]}")
        save_candidates(CANDIDATES_PATH, candidates)

    rejected = [c for c in candidates if c.status == "rejected" and c.note.startswith("auto:")]
    flagged = [c for c in candidates if c.status == "pending"]
    clean = [c for c in candidates if c.status == "auto_ok"]

    # Sample from the clean pile for human spot-check. Without this, a whole
    # class of defect the automated checks cannot see would reach the frozen
    # set unexamined.
    rng = random.Random(args.seed)
    sample = rng.sample(clean, min(args.sample, len(clean)))
    for cand in sample:
        cand.status = "pending"
        cand.note = "spot-check sample"
    save_candidates(CANDIDATES_PATH, candidates)

    print(f"\n  auto-rejected : {len(rejected)}")
    print(f"  flagged       : {len(flagged)}")
    print(f"  passed clean  : {len(clean)}  (of which {len(sample)} sampled for spot-check)")
    print(f"\n  human queue   : {len(flagged) + len(sample)} item(s)")
    print(f"  usage: {client.usage.as_dict()}")
    print("\nNext: uv run python scripts/buildset.py review")
    return 0


BRIEF = """
\033[1mWhat you are checking\033[0m

  You do NOT need to know anything about airlines, and you do NOT need to
  know whether the answer is true in the real world. The filing is the
  ground truth. The highlighted text below IS the evidence.

  For each item, answer one question:

      \033[1mDoes the highlighted text answer the question?\033[0m

  The highlight is a \033[1mlocator\033[0m, not a self-contained quote. It marks WHERE
  in the filing the answer lives. Retrieval returns a whole chunk, so the
  grey text around it comes along too -- a highlight reading
  "Cargo and other 5 % 3 % 2 %" is \033[1mfine\033[0m when the grey text above it
  supplies the year columns. Do not reject for needing nearby context.

  Say \033[1mreject\033[0m if any of these are true:
    1. The answer is not in the highlight OR the grey text right around it.
    2. The question does not say WHICH airline or WHICH year -- the corpus
       holds 3 carriers x 5 years, so "what were fuel costs?" is ambiguous.
    3. The answer written below disagrees with what the document says.

  Say \033[1munsure\033[0m ('u') whenever you cannot tell. That is a real answer, not a
  failure -- unsure items are excluded from the frozen set rather than
  guessed at, and how many there are tells us how much to trust the
  automated pre-screen.

\033[1mKeys\033[0m  a=answers it   r=does not   u=unsure   e=edit question   s=skip   q=save+quit
"""


def _why_queued(cand) -> str:
    """Explain why this item needs a human, so the reviewer knows what to look for."""
    note = (cand.note or "").strip()
    if note.startswith("flagged: "):
        return f"\033[33mAUTOMATED CHECK FLAGGED THIS\033[0m\n  {note[len('flagged: '):]}"
    if "spot-check" in note:
        return (
            "\033[36mRANDOM SPOT-CHECK\033[0m -- the automated checks passed this. "
            "You are here to\n  confirm they were right. Disagreeing is useful information."
        )
    if note.startswith("auto: "):
        return f"\033[33mAUTOMATED NOTE\033[0m\n  {note[len('auto: '):]}"
    return note or "(queued for review)"


def _review(args) -> int:
    base = load_base()
    texts = load_texts(base)
    candidates = load_candidates(CANDIDATES_PATH)
    if not candidates:
        print("No candidates. Run `buildset draft` first.", file=sys.stderr)
        return 1

    pending = [c for c in candidates if c.status == "pending"]
    if args.all:
        pending = candidates

    print(BRIEF)
    print(f"{len(pending)} item(s) to review.\n")

    tally = {"approved": 0, "rejected": 0, "unsure": 0}

    for index, cand in enumerate(pending, start=1):
        print("=" * 78)
        print(f"[{index}/{len(pending)}]  {cand.candidate_id}   type={cand.type}")
        print(f"\n{_why_queued(cand)}")

        print(f"\n\033[1mQUESTION:\033[0m {cand.question}")
        print(f"\033[1mCLAIMED ANSWER:\033[0m {cand.answer}")

        if not cand.gold_spans:
            print(
                "\n\033[1mThis item is labelled UNANSWERABLE\033[0m -- it claims the filings do "
                "not\ncontain the answer. Approve only if the question plausibly asks for "
                "something\na 10-K would not state. If unsure, press 'u'."
            )
        for span in cand.gold_spans:
            text = texts.get(span["doc_id"], "")
            # Generous context: the sentence before and after usually decides
            # whether a span stands on its own, and 90 characters often cut it
            # mid-clause.
            before = text[max(0, span["start"] - 260) : span["start"]]
            body = text[span["start"] : span["end"]]
            after = text[span["end"] : span["end"] + 260]
            print(f"\n\033[1mHIGHLIGHTED TEXT\033[0m from {span['doc_id']}")
            print("  (grey = surrounding text, not part of the label)\n")
            print(f"\033[2m...{before}\033[0m", end="")
            print(f"\033[1;32m{body}\033[0m", end="")
            print(f"\033[2m{after}...\033[0m")

        for span in cand.known_distractors:
            text = texts.get(span["doc_id"], "")
            snippet = text[span["start"] : span["start"] + 150]
            print(f"\n\033[2mDISTRACTOR {span['doc_id']}: {snippet}...\033[0m")

        while True:
            prompt = "\n  Does the highlighted text answer the question? [a/r/u/e/s/q] > "
            choice = input(prompt)
            choice = choice.strip().lower()
            if choice == "a":
                cand.status = "approved"
                tally["approved"] += 1
                break
            if choice == "r":
                cand.status = "rejected"
                reason = input("  what was wrong? (optional) > ").strip()
                cand.note = f"human: {reason}" if reason else "human: rejected on review"
                tally["rejected"] += 1
                break
            if choice == "u":
                # Recorded distinctly, never silently folded into either
                # verdict. An item a human could not adjudicate is not an item
                # the metrics should rest on.
                cand.status = "unsure"
                cand.note = "human: could not determine"
                tally["unsure"] += 1
                break
            if choice == "e":
                new_q = input("  rewritten question > ").strip()
                if new_q:
                    cand.question = new_q
                    gold_text = " ".join(
                        texts[s["doc_id"]][s["start"] : s["end"]] for s in cand.gold_spans
                    )
                    cand.leakage = round(leakage_score(new_q, gold_text), 4)
                    print(f"  leakage now {cand.leakage:.2f}")
                    cand.status = "approved"
                    tally["approved"] += 1
                break
            if choice == "s":
                break
            if choice == "q":
                save_candidates(CANDIDATES_PATH, candidates)
                print(
                    f"\nSaved. approved={tally['approved']} "
                    f"rejected={tally['rejected']} unsure={tally['unsure']}"
                )
                print(f"{sum(c.status == 'approved' for c in candidates)} approved in total.")
                return 0
            print("  use a (answers it), r (does not), u (unsure), e, s, or q")

        save_candidates(CANDIDATES_PATH, candidates)

    approved = sum(c.status == "approved" for c in candidates)
    print(f"\nReview complete. {approved} approved.")
    print("Next: uv run python scripts/buildset.py freeze")
    return 0


def _freeze(args) -> int:
    base = load_base()
    all_candidates = load_candidates(CANDIDATES_PATH)
    # auto_ok passed the automated pre-screen and was not sampled for
    # spot-check; approved was seen by a human. Both enter the set, and the
    # split of the two is reported so the README can say which is which.
    candidates = [c for c in all_candidates if c.status in {"approved", "auto_ok"}]
    human_seen = sum(1 for c in candidates if c.status == "approved")
    # Items a human looked at and could not adjudicate are excluded rather
    # than guessed at. The count is reported because it calibrates everything
    # else: a large number means the pre-screen's confident verdicts deserve
    # less weight than their pass rate suggests.
    unsure = sum(1 for c in all_candidates if c.status == "unsure")
    if not candidates:
        print("No approved candidates.", file=sys.stderr)
        return 1

    if len(candidates) < 60 and not args.allow_small:
        print(
            f"\nOnly {len(candidates)} approved items. Spec Section 8 requires a minimum "
            "of 60 -- below that, confidence intervals are too wide to call anything.\n"
            "Draft and review more, or pass --allow-small to override deliberately.",
            file=sys.stderr,
        )
        return 1

    out_path = REPO_ROOT / base.eval.eval_set_path
    if out_path.exists() and not args.overwrite:
        print(
            f"\n{out_path.name} already exists. The eval set is FROZEN once built "
            "(spec Section 8): adding questions means a new version and a re-run of "
            "every arm. Use --overwrite only if no arm has been run against it.",
            file=sys.stderr,
        )
        return 1

    by_type: dict[str, list[str]] = {}
    with out_path.open("w", encoding="utf-8") as fh:
        for i, cand in enumerate(sorted(candidates, key=lambda c: c.candidate_id), start=1):
            item_id = f"q-{i:03d}"
            by_type.setdefault(cand.type, []).append(item_id)
            fh.write(
                json.dumps(
                    {
                        "id": item_id,
                        "question": cand.question,
                        "type": cand.type,
                        "answer": cand.answer,
                        "gold_spans": cand.gold_spans,
                        "sufficient": cand.sufficient,
                        "known_distractors": cand.known_distractors,
                        "eval_set_version": base.eval.eval_set_version,
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    dev, test = make_split(by_type, args.dev_fraction, args.seed)
    split_path = REPO_ROOT / base.eval.split_path
    with split_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"eval_set_version": base.eval.eval_set_version, "dev": dev, "test": test},
            fh,
            indent=2,
            sort_keys=True,
        )
        fh.write("\n")

    print(f"\nFroze {len(candidates)} items -> {out_path.relative_to(REPO_ROOT)}")
    print(
        f"  excluded as human-unsure: {unsure}\n"
        f"  human-reviewed: {human_seen}  |  automated pre-screen only: "
        f"{len(candidates) - human_seen}"
    )
    print(f"Split: {len(dev)} dev / {len(test)} test -> {split_path.relative_to(REPO_ROOT)}")
    print("\nType mix:")
    for qtype, ids in sorted(by_type.items()):
        print(f"  {qtype:<16} {len(ids):>3}  ({len(ids) / len(candidates):.0%})")
    print("\nNext: uv run python scripts/buildset.py check")
    return 0


def _check(args) -> int:
    """Leakage summary and the Section 8 BM25 difficulty check."""
    base = load_base()
    texts = load_texts(base)
    eval_path = REPO_ROOT / base.eval.eval_set_path
    if not eval_path.exists():
        print(f"{eval_path} not found. Run `buildset freeze` first.", file=sys.stderr)
        return 1

    items = load_eval_set(eval_path)
    scored = [i for i in items if i.scored_for_retrieval]
    print(f"\nEval set: {len(items)} items ({len(scored)} scored for retrieval)")

    print("\nType mix:")
    for qtype, count in sorted(Counter(i.type for i in items).items()):
        print(f"  {qtype:<16} {count:>3}  ({count / len(items):.0%})")

    # --- leakage check ---
    leaks = []
    for item in scored:
        gold = " ".join(texts[s.doc_id][s.start : s.end] for s in item.gold_spans)
        score = leakage_score(item.question, gold)
        if score > LEAKAGE_THRESHOLD:
            leaks.append((item.id, score))

    print(f"\nLeakage check (stopword-excluded Jaccard > {LEAKAGE_THRESHOLD}):")
    if leaks:
        print(f"  FAILED: {len(leaks)} item(s) reuse the passage's wording")
        for item_id, score in sorted(leaks, key=lambda x: -x[1])[:10]:
            print(f"    {item_id}  {score:.2f}")
    else:
        print(f"  PASSED: 0 of {len(scored)} items above threshold")

    # --- BM25 difficulty check ---
    print("\nBM25 difficulty check (building sparse index)...")
    index = BM25Index(build_chunks(base))
    k = base.eval.k_primary
    threshold = base.eval.overlap_threshold

    hits = 0
    for item in scored:
        retrieved = index.search(item.question, k)
        matched = set()
        for span_i, span in enumerate(item.gold_spans):
            for sc in retrieved:
                if sc.chunk.doc_id != span.doc_id:
                    continue
                overlap = min(sc.chunk.end, span.end) - max(sc.chunk.start, span.start)
                covers = sc.chunk.start <= span.start and sc.chunk.end >= span.end
                if covers or (overlap > 0 and overlap >= threshold * span.length):
                    matched.add(span_i)
                    break
        ok = len(matched) == len(item.gold_spans) if item.sufficient == "all" else len(matched) >= 1
        hits += int(ok)

    recall = hits / len(scored) if scored else 0.0
    print(f"  BM25-only recall@{k}: {recall:.3f} ({hits}/{len(scored)})")
    if recall > BM25_DIFFICULTY_THRESHOLD:
        print(
            f"  FAILED: above {BM25_DIFFICULTY_THRESHOLD}. The questions are still too "
            "lexical -- BM25 alone nearly solves the set, so it measures term overlap "
            "rather than retrieval. Rewrite the offending items."
        )
        return 1
    print(f"  PASSED: at or below {BM25_DIFFICULTY_THRESHOLD}")

    return 1 if leaks else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("draft", help="sample passages and draft questions")
    p.add_argument("--n", type=int, default=90)
    p.add_argument("--seed", type=int, default=20240921)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between API calls")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="discard existing candidates instead of resuming from them",
    )

    p = sub.add_parser("review", help="human approve/rewrite/reject")
    p.add_argument("--all", action="store_true", help="revisit already-reviewed items")

    p = sub.add_parser("freeze", help="write eval_set_v1.jsonl and split.json")
    p.add_argument("--dev-fraction", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=20240921)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow-small", action="store_true")

    p = sub.add_parser("validate", help="automated pre-screen + sample a human spot-check")
    p.add_argument("--sample", type=int, default=30, help="clean items to queue for a human")
    p.add_argument("--seed", type=int, default=20240921)
    p.add_argument("--no-llm", action="store_true", help="deterministic checks only")

    sub.add_parser("check", help="leakage and BM25 difficulty checks")

    args = parser.parse_args()
    configure_logging(fmt="console")

    return {
        "draft": _draft,
        "validate": _validate,
        "review": _review,
        "freeze": _freeze,
        "check": _check,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
