#!/usr/bin/env python
"""Paired bootstrap comparison between two run artifacts (spec Section 9).

    uv run python scripts/compare_arms.py runs/<baseline_run> runs/<treatment_run>

Reports differences as Section 9 requires -- never a bare pair of numbers, and
a difference is called real only when the 95% interval excludes zero.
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
from src.eval.bootstrap import compare_all_metrics  # noqa: E402
from src.eval.metrics import ItemScores  # noqa: E402


def load_scores(run_dir: Path, k_primary: int, k_secondary: int) -> list[ItemScores]:
    """Rebuild per-item scores from a committed run artifact.

    Read back from the artifact rather than recomputed, so a comparison can
    only ever reflect what a run actually recorded.
    """
    path = run_dir / "per_item.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    scores: list[ItemScores] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        metrics = row.get("metrics")
        if not row.get("scored_for_retrieval") or metrics is None:
            continue
        scores.append(
            ItemScores(
                item_id=row["item_id"],
                recall=float(metrics[f"recall@{k_primary}"]),
                mrr=float(metrics[f"mrr@{k_primary}"]),
                precision=float(metrics[f"precision@{k_primary}"]),
                ndcg=float(metrics[f"ndcg@{k_secondary}"]),
            )
        )
    return scores


def _arm_name(run_dir: Path) -> str:
    try:
        return json.loads((run_dir / "metrics.json").read_text())["arm"]
    except Exception:  # noqa: BLE001
        return run_dir.name


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args()

    base_cfg = load_base()
    k1, k2 = base_cfg.eval.k_primary, base_cfg.eval.k_secondary
    iterations = args.iterations or base_cfg.eval.bootstrap_iterations

    baseline = load_scores(args.baseline, k1, k2)
    treatment = load_scores(args.treatment, k1, k2)
    if not baseline or not treatment:
        print("One or both runs recorded no scored items.", file=sys.stderr)
        return 1

    comparisons = compare_all_metrics(
        baseline, treatment, iterations=iterations, seed=base_cfg.eval.bootstrap_seed
    )

    if args.json:
        print(json.dumps({m: c.as_dict() for m, c in comparisons.items()}, indent=2))
        return 0

    base_name, treat_name = _arm_name(args.baseline), _arm_name(args.treatment)
    print(f"\n{base_name}  ->  {treat_name}")
    print(f"{len(baseline)} paired items, {iterations:,} bootstrap resamples\n")

    for metric in ("recall", "mrr", "precision", "ndcg"):
        c = comparisons[metric]
        verdict = "REAL " if c.is_significant else "  -  "
        print(f"  {verdict} {c.describe()}")

    real = [m for m, c in comparisons.items() if c.is_significant]
    print(
        f"\n{len(real)} of 4 metrics show a difference whose 95% interval excludes zero"
        + (f": {', '.join(real)}" if real else "")
    )
    print(
        "\nA difference whose interval includes zero is inconclusive, not absent. "
        "At this sample size only differences of roughly 10 points resolve reliably.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
