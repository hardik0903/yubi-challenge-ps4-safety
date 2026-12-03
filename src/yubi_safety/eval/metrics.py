"""Metrics that state their own uncertainty.

A precision number on 40 positives is not a precision number, it is a rumour.
Every rate in this module is reported with a Wilson score interval, and every
probability is reported both as a Brier score (proper, punishes sharp wrong
answers) and as expected calibration error (readable, binned). The binning
convention is fixed (equal-width, ``n_bins``) so two runs are comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

__all__ = [
    "CalibrationReport",
    "ConfusionCounts",
    "coverage_risk_curve",
    "macro_scores",
    "wilson_interval",
]

Z_95 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Chosen over the normal approximation because rates near 0 or 1 (which is
    exactly where a compliance metric lives) make the normal interval produce
    negative bounds and absurd widths.
    """
    if trials <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > trials:
        raise ValueError("successes must be within [0, trials]")
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = (z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def support(self) -> int:
        return self.tp + self.fn

    @property
    def predicted_positive(self) -> int:
        return self.tp + self.fp

    @property
    def precision(self) -> float:
        return self.tp / self.predicted_positive if self.predicted_positive else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.support if self.support else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def specificity(self) -> float:
        negatives = self.tn + self.fp
        return self.tn / negatives if negatives else 0.0

    def to_dict(self) -> dict[str, float | int | list[float]]:
        precision_ci = wilson_interval(self.tp, self.predicted_positive)
        recall_ci = wilson_interval(self.tp, self.support)
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "support": self.support,
            "precision": round(self.precision, 6),
            "precision_ci95": [round(v, 6) for v in precision_ci],
            "recall": round(self.recall, 6),
            "recall_ci95": [round(v, 6) for v in recall_ci],
            "f1": round(self.f1, 6),
            "specificity": round(self.specificity, 6),
        }


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    bins: tuple[tuple[float, float, int], ...]  # (lower, upper, count)
    bin_true_rate: tuple[float, ...]
    bin_mean_score: tuple[float, ...]
    brier: float
    ece: float
    n: int

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "brier": round(self.brier, 6),
            "ece": round(self.ece, 6),
            "bins": [
                {
                    "range": [round(lo, 3), round(hi, 3)],
                    "count": count,
                    "mean_score": round(score, 6),
                    "true_rate": round(rate, 6),
                }
                for (lo, hi, count), score, rate in zip(
                    self.bins, self.bin_mean_score, self.bin_true_rate
                )
            ],
        }


def calibration_report(
    scores: Sequence[float], labels: Sequence[bool], *, n_bins: int = 10
) -> CalibrationReport:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not scores:
        return CalibrationReport((), (), (), 0.0, 0.0, 0)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    brier = sum((s - (1.0 if y else 0.0)) ** 2 for s, y in zip(scores, labels)) / len(scores)
    edges = [i / n_bins for i in range(n_bins + 1)]
    bins, true_rates, mean_scores = [], [], []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        members = [
            (s, y)
            for s, y in zip(scores, labels)
            if (lo <= s < hi) or (i == n_bins - 1 and s == hi)
        ]
        if not members:
            continue
        count = len(members)
        mean_score = sum(s for s, _ in members) / count
        true_rate = sum(1 for _, y in members if y) / count
        bins.append((lo, hi, count))
        mean_scores.append(mean_score)
        true_rates.append(true_rate)
        ece += (count / len(scores)) * abs(true_rate - mean_score)
    return CalibrationReport(
        bins=tuple(bins),
        bin_true_rate=tuple(true_rates),
        bin_mean_score=tuple(mean_scores),
        brier=brier,
        ece=ece,
        n=len(scores),
    )


def coverage_risk_curve(
    confidence: Sequence[float], correct: Sequence[bool], *, points: int = 10
) -> list[dict[str, float]]:
    """Risk/coverage curve for selective prediction.

    Sort by confidence descending, sweep the acceptance threshold, and report
    (coverage, error_rate) pairs. This is the honest way to describe an
    abstention band: "we defer 4% of calls and error at 0.3% on the rest"
    rather than a single accuracy number that hides the deferral.
    """
    if len(confidence) != len(correct):
        raise ValueError("confidence and correct must have equal length")
    if not confidence:
        return []
    order = sorted(range(len(confidence)), key=lambda i: -confidence[i])
    curve = []
    for step in range(1, points + 1):
        k = max(1, round(len(order) * step / points))
        accepted = order[:k]
        errors = sum(0 if correct[i] else 1 for i in accepted)
        curve.append(
            {
                "coverage": round(k / len(order), 6),
                "error_rate": round(errors / k, 6),
                "n": k,
            }
        )
    return curve


def macro_scores(per_class: Mapping[str, ConfusionCounts]) -> dict[str, float]:
    if not per_class:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    n = len(per_class)
    return {
        "precision": round(sum(c.precision for c in per_class.values()) / n, 6),
        "recall": round(sum(c.recall for c in per_class.values()) / n, 6),
        "f1": round(sum(c.f1 for c in per_class.values()) / n, 6),
    }


def as_counts(pairs: Iterable[tuple[bool, bool]]) -> ConfusionCounts:
    tp = fp = tn = fn = 0
    for gold, predicted in pairs:
        if gold and predicted:
            tp += 1
        elif gold:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1
    return ConfusionCounts(tp=tp, fp=fp, tn=tn, fn=fn)
