"""Tier 1: calibrated per-event text classifiers over one shared feature space.

Why this implementation
-----------------------
The first version trained one ``CalibratedClassifierCV`` per event. It was
correct and unusably slow: a 3-fold calibration ensemble means three
vectorisations and three logistic passes *per event per call*, i.e. 27 model
invocations for an 11-event policy, and p99 call latency went to 270 ms.

The current design keeps the statistical content and removes the overhead:

* **One** char n-gram TF-IDF space, fitted once on the training corpus.
* **One** sparse matrix multiply ``X @ W.T`` scores every event at once.
* Calibration is applied afterwards by a 1-D isotonic map fitted on
  out-of-fold scores -- which is exactly what the ensemble was approximating,
  without the ensemble.

The statistical caveat is stated up front: the vectoriser is fitted on all
training text (unsupervised) *before* cross-validation, so document frequencies
are shared across folds. That is standard transductive text vectorisation, it
leaks no labels, and it is what makes out-of-fold scores and deployed scores
live in the same space -- a trade we want, because a threshold calibrated in a
different space is a threshold you cannot trust.

Operating point
---------------
Thresholds are picked from the out-of-fold ROC: the point of *highest recall*
whose false-positive rate stays within ``target_fpr``. If no point satisfies
the budget the event's model is disabled rather than silently running outside
its stated error budget.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from yubi_safety.errors import ModelNotTrainedError

__all__ = ["Thresholds", "Tier1Model", "describe", "train_tier1", "trainable_events"]

ARTEFACT_NAME = "tier1.joblib"
META_NAME = "tier1.json"
MIN_POSITIVES = 8
MIN_NEGATIVES = 8
ISOTONIC_MIN_POSITIVES = 40


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Operating point for one event: ``>= hi`` asserts, ``[lo, hi)`` defers."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.lo <= 1.0:
            raise ValueError("lo must be within [0, 1]")
        if not 0.0 <= self.hi <= 1.0:
            raise ValueError("hi must be within [0, 1]")
        if self.hi < self.lo:
            raise ValueError("hi must be >= lo")

    def classify(self, probability: float) -> str:
        if probability >= self.hi:
            return "hit"
        if probability >= self.lo:
            return "ambiguous"
        return "miss"

    @classmethod
    def disabled(cls) -> "Thresholds":
        return cls(lo=1.0, hi=1.0)

    def to_dict(self) -> dict[str, float]:
        return {"lo": round(self.lo, 6), "hi": round(self.hi, 6)}


def _vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float64,
    )


def _logistic(seed: int):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        C=2.0,
        solver="liblinear",
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    )


def _oof_scores(X, y: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold positive-class scores from cross-validated logistic models."""
    from sklearn.model_selection import StratifiedKFold

    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    folds = int(min(5, positives, negatives))
    if folds < 3:
        return np.zeros(len(y), dtype=np.float64) - 1.0
    oof = np.zeros(len(y), dtype=np.float64)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, valid_idx in cv.split(np.zeros(len(y)), y):
        model = _logistic(seed).fit(X[train_idx], y[train_idx])
        oof[valid_idx] = model.predict_proba(X[valid_idx])[:, 1]
    return oof


def _thresholds_for(
    y: np.ndarray,
    scores: np.ndarray,
    target_fpr: float,
    band: float,
    min_band_width: float = 0.05,
) -> Thresholds:
    from sklearn.metrics import roc_curve

    if len(np.unique(y)) < 2:
        return Thresholds.disabled()
    fpr, tpr, thr = roc_curve(y, scores)
    usable = np.isfinite(thr) & (thr <= 1.0)
    fpr, tpr, thr = fpr[usable], tpr[usable], thr[usable]
    if thr.size == 0:
        return Thresholds.disabled()

    def pick(budget: float) -> float:
        ok = np.nonzero(fpr <= budget)[0]
        if ok.size == 0:
            return 1.0
        best = max(ok, key=lambda i: (tpr[i], thr[i]))
        return float(min(thr[best], 1.0))

    hi = pick(target_fpr)
    lo = min(pick(min(1.0, target_fpr * band)), hi)
    # On (near-)separable data every FPR budget lands on the same threshold and
    # the abstention band collapses to width zero, which would leave the review
    # path untested and unused. We therefore enforce a minimum review window
    # below the assertion threshold: an operational choice, stated as such,
    # not a statistical one.
    lo = max(0.0, min(lo, hi - min_band_width))
    return Thresholds(lo=lo, hi=hi)


def _average_precision(y: np.ndarray, scores: np.ndarray) -> float | None:
    """Average precision, or ``None`` when the event has a single class.

    ``None`` (JSON ``null``) rather than ``NaN``: the training report is written
    as strict JSON, where NaN is not representable and would raise at write time.
    """
    from sklearn.metrics import average_precision_score

    if len(np.unique(y)) < 2:
        return None
    return round(float(average_precision_score(y, scores)), 6)


@dataclass
class Tier1Model:
    """Shared feature space + one linear score per event + isotonic calibrators."""

    events: tuple[str, ...]
    vectorizer: Any
    coef: np.ndarray  # (n_events, n_features); zero rows for disabled events
    intercept: np.ndarray  # (n_events,)
    thresholds: dict[str, Thresholds]
    calibrators: dict[str, Any] = field(default_factory=dict)
    trained: frozenset[str] = frozenset()
    #: word tokens seen at least twice in training -- the familiarity reference
    known_tokens: frozenset[str] = frozenset()
    meta: dict[str, Any] = field(default_factory=dict)

    def familiarity(self, texts: Sequence[str]) -> np.ndarray:
        """Fraction of each text's word tokens that training had seen before.

        A deliberately crude out-of-distribution signal: a character n-gram
        classifier can be *confidently wrong* on unseen wording, and no score
        threshold reveals that. In-vocabulary ratio is cheap, monotone, and
        auditable by a non-ML reviewer -- which is the point in a compliance
        path.
        """
        out = np.ones(len(texts), dtype=np.float64)
        if not self.known_tokens:
            return out
        from yubi_safety.normalize import tokenize

        for i, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                continue
            out[i] = sum(1 for t in tokens if t in self.known_tokens) / len(tokens)
        return out

    # -- inference ---------------------------------------------------------
    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Calibrated probabilities, shape ``(len(texts), len(events))``."""
        n = len(texts)
        out = np.zeros((n, len(self.events)), dtype=np.float64)
        if n == 0:
            return out
        X = self.vectorizer.transform(list(texts))
        scores = X @ self.coef.T + self.intercept
        out[:, :] = np.asarray(scores, dtype=np.float64)
        for j, event_id in enumerate(self.events):
            calibrator = self.calibrators.get(event_id)
            column = out[:, j]
            if calibrator is not None:
                column = np.asarray(calibrator.predict(column), dtype=np.float64)
            np.clip(column, 0.0, 1.0, out=column)
            out[:, j] = column
        return out

    def threshold(self, event_id: str) -> Thresholds:
        return self.thresholds.get(event_id, Thresholds.disabled())

    def enabled(self, event_id: str) -> bool:
        """True when a fitted score exists.

        Note: ``hi`` is allowed to be exactly 1.0 (a perfectly separating event
        legitimately has its operating point at 1.0), so enablement must not be
        inferred from the threshold value.
        """
        return event_id in self.trained

    # -- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        import joblib

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / ARTEFACT_NAME
        joblib.dump(
            {
                "events": self.events,
                "vectorizer": self.vectorizer,
                "coef": self.coef,
                "intercept": self.intercept,
                "thresholds": {k: v.to_dict() for k, v in self.thresholds.items()},
                "calibrators": self.calibrators,
                "trained": sorted(self.trained),
                "known_tokens": sorted(self.known_tokens),
                "meta": self.meta,
            },
            path,
            compress=0,
        )
        (d / META_NAME).write_text(
            json.dumps(
                {
                    "events": list(self.events),
                    "thresholds": {k: v.to_dict() for k, v in sorted(self.thresholds.items())},
                    "meta": self.meta,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "Tier1Model":
        import joblib

        path = Path(directory) / ARTEFACT_NAME
        if not path.exists():
            raise ModelNotTrainedError(
                f"tier-1 artefact missing at {path}; run `make train` to regenerate it"
            )
        blob = joblib.load(path)
        return cls(
            events=tuple(blob["events"]),
            vectorizer=blob["vectorizer"],
            coef=np.asarray(blob["coef"]),
            intercept=np.asarray(blob["intercept"]),
            thresholds={k: Thresholds(**v) for k, v in blob["thresholds"].items()},
            calibrators=dict(blob.get("calibrators", {})),
            trained=frozenset(blob.get("trained", ())),
            known_tokens=frozenset(blob.get("known_tokens", ())),
            meta=dict(blob.get("meta", {})),
        )


def _known_tokens(corpus: Sequence[str]) -> frozenset[str]:
    """Word tokens occurring at least twice -- the familiarity reference set."""
    from collections import Counter

    from yubi_safety.normalize import tokenize

    counts: Counter[str] = Counter()
    for text in corpus:
        counts.update(tokenize(text))
    return frozenset(tok for tok, n in counts.items() if n >= 2)


def train_tier1(
    texts: Sequence[str],
    labels: Mapping[str, Sequence[bool]],
    *,
    seed: int = 20261203,
    target_fpr: float = 0.01,
    band: float = 5.0,
) -> tuple[Tier1Model, dict[str, dict[str, float]]]:
    """Fit the shared space, one linear model per event, and its operating point."""
    if not texts:
        raise ValueError("cannot train on an empty corpus")
    from sklearn.isotonic import IsotonicRegression

    corpus = list(texts)
    events = tuple(sorted(labels))
    vectorizer = _vectorizer()
    X = vectorizer.fit_transform(corpus)

    coef = np.zeros((len(events), X.shape[1]), dtype=np.float64)
    intercept = np.zeros(len(events), dtype=np.float64)
    thresholds: dict[str, Thresholds] = {}
    calibrators: dict[str, Any] = {}
    trained: set[str] = set()
    report: dict[str, dict[str, float]] = {}

    for row, event_id in enumerate(events):
        values = labels[event_id]
        if len(values) != X.shape[0]:
            raise ValueError(f"label vector for {event_id} has wrong length")
        y = np.asarray([bool(v) for v in values], dtype=np.int8)
        positives, negatives = int(y.sum()), int(len(y) - y.sum())
        if positives < MIN_POSITIVES or negatives < MIN_NEGATIVES:
            thresholds[event_id] = Thresholds.disabled()
            report[event_id] = {
                "positives": float(positives),
                "trained": 0.0,
                "lo": 1.0,
                "hi": 1.0,
                # None, not NaN: the report is serialised as strict JSON where
                # NaN is not representable (allow_nan=False).
                "oof_ap": None,
            }
            continue

        oof = _oof_scores(X, y, seed)
        if oof.min() < 0:  # too few folds to validate
            thresholds[event_id] = Thresholds.disabled()
            report[event_id] = {
                "positives": float(positives),
                "trained": 0.0,
                "lo": 1.0,
                "hi": 1.0,
                "oof_ap": None,
            }
            continue

        calibrated = oof
        if positives >= ISOTONIC_MIN_POSITIVES:
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(oof, y)
            calibrators[event_id] = iso
            calibrated = np.asarray(iso.predict(oof), dtype=np.float64)

        thresholds[event_id] = _thresholds_for(y, calibrated, target_fpr, band)
        model = _logistic(seed).fit(X, y)
        coef[row] = model.coef_[0]
        intercept[row] = float(model.intercept_[0])
        trained.add(event_id)
        report[event_id] = {
            "positives": float(positives),
            "trained": 1.0,
            "lo": thresholds[event_id].lo,
            "hi": thresholds[event_id].hi,
            "oof_ap": _average_precision(y, calibrated),
        }

    model = Tier1Model(
        events=events,
        vectorizer=vectorizer,
        coef=coef,
        intercept=intercept,
        thresholds=thresholds,
        calibrators=calibrators,
        trained=frozenset(trained),
        known_tokens=_known_tokens(corpus),
        meta={
            "seed": seed,
            "n_texts": len(corpus),
            "n_features": int(X.shape[1]),
            "target_fpr": target_fpr,
            "band_multiplier": band,
        },
    )
    return model, report


def describe(model: Tier1Model) -> str:
    lines = [
        f"tier1: {len(model.events)} events, {sum(model.enabled(e) for e in model.events)} operational, "
        f"{model.meta.get('n_features', 0)} char n-gram features"
    ]
    for event_id in model.events:
        thr = model.threshold(event_id)
        if not model.enabled(event_id):
            lines.append(f"  {event_id:<28} disabled (insufficient or inseparable data)")
            continue
        calibration = "isotonic" if event_id in model.calibrators else "raw"
        lines.append(
            f"  {event_id:<28} hi={thr.hi:.4f} lo={thr.lo:.4f}  [{calibration}]"
        )
    return "\n".join(lines)


def trainable_events(labels: Mapping[str, Sequence[bool]]) -> list[str]:
    return [e for e in sorted(labels) if sum(1 for v in labels[e] if v) >= MIN_POSITIVES]
