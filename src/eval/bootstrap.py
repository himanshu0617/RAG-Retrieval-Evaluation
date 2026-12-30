"""Paired bootstrap confidence intervals (spec Section 9).

    Resample question indices with replacement 10,000 times, compute the metric
    difference between two arms on each resample, report the 2.5th and 97.5th
    percentiles.

Paired matters. The two arms are evaluated on the SAME questions, so the
per-question difference is the unit of interest. Resampling each arm
independently would throw away that pairing and produce intervals far wider
than the evidence warrants -- which in practice means declaring real
improvements inconclusive.

Section 9's reporting rule is enforced by ``Comparison.is_significant``: a
difference is real only when the 95% interval excludes zero. Anything else is
reported as inconclusive, with the interval shown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.eval.metrics import ItemScores


@dataclass(frozen=True)
class Comparison:
    """One arm-vs-arm difference on one metric."""

    metric: str
    baseline_mean: float
    treatment_mean: float
    difference: float
    ci_low: float
    ci_high: float
    n_items: int
    iterations: int

    @property
    def is_significant(self) -> bool:
        """True only when the 95% interval excludes zero (Section 9)."""
        return (self.ci_low > 0 and self.ci_high > 0) or (self.ci_low < 0 and self.ci_high < 0)

    def describe(self) -> str:
        """Phrase results as Section 9 requires, never as a bare pair of numbers."""
        head = (
            f"{self.metric} {self.baseline_mean:.2f} -> {self.treatment_mean:.2f}, "
            f"paired 95% CI [{self.ci_low:+.2f}, {self.ci_high:+.2f}]"
        )
        return head if self.is_significant else f"{head} (inconclusive: interval includes zero)"

    def as_dict(self) -> dict[str, float | str | bool | int]:
        return {
            "metric": self.metric,
            "baseline_mean": round(self.baseline_mean, 6),
            "treatment_mean": round(self.treatment_mean, 6),
            "difference": round(self.difference, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "significant": self.is_significant,
            "n_items": self.n_items,
            "iterations": self.iterations,
        }


def _aligned(
    baseline: list[ItemScores],
    treatment: list[ItemScores],
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Align two arms' scores by item id.

    Comparing arms evaluated on different question sets is meaningless, so a
    mismatch raises rather than silently intersecting.
    """
    base_by_id = {s.item_id: s for s in baseline}
    treat_by_id = {s.item_id: s for s in treatment}
    if set(base_by_id) != set(treat_by_id):
        missing = set(base_by_id) ^ set(treat_by_id)
        raise ValueError(
            f"arms were scored on different items; {len(missing)} differ, e.g. "
            f"{sorted(missing)[:5]}. A paired comparison requires the same questions."
        )

    ids = sorted(base_by_id)
    return (
        np.array([getattr(base_by_id[i], metric) for i in ids], dtype=np.float64),
        np.array([getattr(treat_by_id[i], metric) for i in ids], dtype=np.float64),
    )


def paired_bootstrap(
    baseline: list[ItemScores],
    treatment: list[ItemScores],
    metric: str = "recall",
    iterations: int = 10_000,
    seed: int = 20240921,
    confidence: float = 0.95,
) -> Comparison:
    """Paired bootstrap CI for treatment minus baseline on one metric."""
    base, treat = _aligned(baseline, treatment, metric)
    n = len(base)
    if n == 0:
        raise ValueError("no items to compare")

    rng = np.random.default_rng(seed)
    # One index draw per iteration, applied to BOTH arms -- that is the pairing.
    indices = rng.integers(0, n, size=(iterations, n))
    diffs = (treat[indices] - base[indices]).mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(diffs, [100 * tail, 100 * (1 - tail)])

    return Comparison(
        metric=metric,
        baseline_mean=float(base.mean()),
        treatment_mean=float(treat.mean()),
        difference=float(treat.mean() - base.mean()),
        ci_low=float(low),
        ci_high=float(high),
        n_items=n,
        iterations=iterations,
    )


def compare_all_metrics(
    baseline: list[ItemScores],
    treatment: list[ItemScores],
    iterations: int = 10_000,
    seed: int = 20240921,
) -> dict[str, Comparison]:
    return {
        metric: paired_bootstrap(baseline, treatment, metric, iterations, seed)
        for metric in ("recall", "mrr", "precision", "ndcg")
    }
