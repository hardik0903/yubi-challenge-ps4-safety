"""Evaluation: seeded corpus generation, metrics and the audit harness."""

from yubi_safety.eval.metrics import (
    CalibrationReport,
    ConfusionCounts,
    coverage_risk_curve,
    wilson_interval,
)
from yubi_safety.eval.synth import Sample, generate_corpus, iter_records

__all__ = [
    "CalibrationReport",
    "ConfusionCounts",
    "Sample",
    "coverage_risk_curve",
    "generate_corpus",
    "iter_records",
    "wilson_interval",
]
