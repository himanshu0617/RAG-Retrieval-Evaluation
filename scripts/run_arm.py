#!/usr/bin/env python
"""Execute one arm of the ladder and write its run artifact (spec M3).

    uv run python scripts/run_arm.py configs/arms/a_dense.yaml --split dev
    uv run python scripts/run_arm.py configs/arms/a_dense.yaml \
        --eval-set evalset/dummy_smoke_v0.jsonl --split all

The test split is run ONCE per arm, at the end (spec Section 2.2). Nothing is
tuned against it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_resolved  # noqa: E402
from src.env import load_dotenv  # noqa: E402
from src.eval.artifact import validate_artifact  # noqa: E402
from src.eval.dataset import load_eval_set  # noqa: E402
from src.eval.runner import load_items, run_arm  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("arm", help="path to an arm config, e.g. configs/arms/a_dense.yaml")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument(
        "--eval-set",
        help="override the configured eval set (used for harness smoke tests)",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="also generate and judge answers (needs GEMINI_API_KEY; costs quota)",
    )
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--log-format", choices=["json", "console"], default="console")
    args = parser.parse_args()

    configure_logging(fmt=args.log_format)
    load_dotenv()
    cfg = load_resolved(args.arm)

    if args.eval_set:
        eval_path = REPO_ROOT / args.eval_set
        items, split_path = load_eval_set(eval_path), None
        if args.split != "all":
            print(
                f"--eval-set overrides the configured set, so --split {args.split} "
                "does not apply; running all items.",
                file=sys.stderr,
            )
    else:
        items, eval_path, split_path, _ = load_items(cfg, args.split)

    if not items:
        print("No eval items selected.", file=sys.stderr)
        return 1

    print(f"\nArm      : {cfg.arm.name}")
    print(f"Config   : {cfg.config_hash()}")
    print(f"Eval set : {eval_path.name} ({len(items)} items)")
    print(f"Depth    : {cfg.arm.candidate_depth} candidates, k={cfg.base.eval.k_primary}\n")

    run_dir = run_arm(
        cfg,
        items,
        eval_path,
        split_path,
        REPO_ROOT / args.runs_dir,
        split=args.split,
        generate=args.generate,
    )

    problems = validate_artifact(run_dir)
    # --runs-dir may point outside the repo (scratch runs during tuning), in
    # which case a relative path is not expressible -- show the absolute one
    # rather than dying after the artifact has already been written.
    try:
        shown = run_dir.relative_to(REPO_ROOT)
    except ValueError:
        shown = run_dir
    print(f"\nArtifact : {shown}")
    if problems:
        print("INCOMPLETE:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("All seven required artifact files present and non-empty.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
