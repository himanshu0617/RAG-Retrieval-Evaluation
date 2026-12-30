#!/usr/bin/env python
"""Per-tag failure breakdown and the arm-to-arm change table (spec M7).

    uv run python scripts/failures.py runs/<arm_a_dev> runs/<arm_d_dev>

The headline of a failure analysis is the change between arms, not either
arm's own distribution: a tag that shrinks tells you what the treatment fixed,
and a tag that grows tells you what it broke.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.eval.dataset import load_eval_set, load_split, select  # noqa: E402
from src.eval.failures import TAGS, counts, tag_run  # noqa: E402
from src.ingest.pipeline import build_chunks, load_texts  # noqa: E402


def read_run(run_dir: Path) -> tuple[str, dict[str, dict]]:
    arm = json.loads((run_dir / "metrics.json").read_text())["arm"]
    per_item = {}
    with (run_dir / "per_item.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            per_item[rec["item_id"]] = rec
    return arm, per_item


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("baseline", type=Path)
    ap.add_argument("treatment", type=Path)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default="runs/failure_analysis.json")
    args = ap.parse_args()

    base = load_base()
    items = select(
        load_eval_set(REPO_ROOT / base.eval.eval_set_path),
        load_split(REPO_ROOT / base.eval.split_path),
        args.split,
    )
    chunks = build_chunks(base)
    texts = load_texts(base)
    gold_texts = {
        i.id: " ".join(texts[s.doc_id][s.start : s.end] for s in i.gold_spans)
        for i in items
        if i.gold_spans
    }
    k = base.eval.k_primary
    thr = base.eval.overlap_threshold

    report = {}
    for label, run_dir in (("baseline", args.baseline), ("treatment", args.treatment)):
        arm, per_item = read_run(run_dir)
        misses = tag_run(items, per_item, k, chunks, thr, gold_texts)
        report[label] = {
            "arm": arm,
            "run": run_dir.name,
            "misses": len(misses),
            "counts": counts(misses),
            "detail": [{"item_id": m.item_id, "tag": m.tag, "why": m.detail} for m in misses],
        }

    b, t = report["baseline"], report["treatment"]
    print(f"\nFailure analysis on the {args.split} split, k={k}")
    print(f"{b['arm']} -> {t['arm']}\n")
    print(f"{'tag':<26}{b['arm']:>16}{t['arm']:>18}{'change':>9}")
    print("-" * 69)
    for tag in TAGS:
        x, y = b["counts"][tag], t["counts"][tag]
        if x or y:
            print(f"{tag:<26}{x:>16}{y:>18}{y - x:>+9}")
    print("-" * 69)
    print(f"{'TOTAL MISSES':<26}{b['misses']:>16}{t['misses']:>18}{t['misses'] - b['misses']:>+9}")

    dest = REPO_ROOT / args.out
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {dest.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
