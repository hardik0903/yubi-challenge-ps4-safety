"""Turn a corpus of :class:`Sample` into a scoreboard.

Three levels of measurement, deliberately separated because they fail
differently:

* **Event level** -- did we find the utterance? (recall/precision per event,
  plus calibration of the tier-1 probabilities)
* **Rule level** -- did the exact monitors reach the right verdict given the
  detected events? (this is where a detection error becomes a compliance error)
* **Call level** -- what did we actually tell the business? ``clean`` /
  ``violation`` / ``review``, and how much of the traffic we auto-decide.

The metric that matters most is not accuracy: it is **false-clean rate** -- a
breached call reported as ``clean``. Everything else costs review time; that
one costs credibility and, in a regulated setting, a fine.
"""

from __future__ import annotations

import platform
from typing import Any, Mapping, Sequence

from yubi_safety.detect.tier1 import Tier1Model
from yubi_safety.eval.metrics import (
    as_counts,
    calibration_report,
    coverage_risk_curve,
    wilson_interval,
)
from yubi_safety.eval.synth import Sample, corpus_digest
from yubi_safety.model import VERDICT_CLEAN, VERDICT_REVIEW, VERDICT_VIOLATION
from yubi_safety.pipeline.audit import Auditor
from yubi_safety.policy.monitors import STATUS_VIOLATED
from yubi_safety.policy.schema import Policy

__all__ = ["environment", "evaluate_corpus", "evaluate_tier1"]


def environment() -> dict[str, str]:
    """Everything a reader needs to judge whether the numbers are comparable."""
    import numpy
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def evaluate_corpus(
    samples: Sequence[Sample],
    auditor: Auditor,
    policy: Policy,
    *,
    seed: int = 20261203,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot evaluate an empty corpus")

    verdict_matrix: dict[str, dict[str, int]] = {
        gold: {pred: 0 for pred in (VERDICT_CLEAN, VERDICT_REVIEW, VERDICT_VIOLATION)}
        for gold in (VERDICT_CLEAN, VERDICT_VIOLATION)
    }
    per_rule_pairs: dict[str, list[tuple[bool, bool]]] = {r.id: [] for r in policy.rules}
    rule_deferred: dict[str, int] = {r.id: 0 for r in policy.rules}
    # Breaches we escalated instead of asserting. Tracked separately because
    # counting them as "missed" makes a deferral look like a silent failure --
    # the two have completely different operational meanings.
    rule_deferred_breaches: dict[str, int] = {r.id: 0 for r in policy.rules}
    per_event_pairs: dict[str, list[tuple[bool, bool]]] = {}
    review_total = 0
    review_correct = 0
    call_conf: list[float] = []
    call_correct: list[bool] = []
    scenario_counts: dict[str, int] = {}

    for sample in samples:
        report, bundle = auditor.audit(sample.call)
        scenario_counts[sample.scenario] = scenario_counts.get(sample.scenario, 0) + 1
        verdict_matrix[sample.gold_verdict][report.verdict] += 1

        predicted_rules = {v.rule_id for v in report.violations}
        for rule in policy.rules:
            gold_hit = sample.gold_status.get(rule.id) == STATUS_VIOLATED
            deferred = rule.id in report.undetermined_rules
            per_rule_pairs[rule.id].append((gold_hit, rule.id in predicted_rules))
            if deferred:
                rule_deferred[rule.id] += 1
                if gold_hit and rule.id not in predicted_rules:
                    rule_deferred_breaches[rule.id] += 1

        for event_id in {e.id for e in policy.events}:
            gold_turns = set(sample.gold_events.get(event_id, ()))
            pred_turns = set(bundle.hits.get(event_id, ()))
            gold_rows = per_event_pairs.setdefault(event_id, [])
            for turn_index in _judged_turns(gold_turns, pred_turns):
                gold_rows.append((turn_index in gold_turns, turn_index in pred_turns))

        for item in bundle.review:
            review_total += 1
            truth = set(sample.gold_events.get(item.event_id, ()))
            review_correct += int(item.turn in truth)

        confidence = min((v.confidence for v in report.violations), default=1.0)
        call_conf.append(float(confidence))
        call_correct.append(report.verdict != VERDICT_REVIEW and _call_is_correct(sample, report.verdict))

    per_rule = {}
    for rule in policy.rules:
        counts = as_counts(per_rule_pairs[rule.id])
        escalated = rule_deferred_breaches[rule.id]
        decided_support = counts.support - escalated
        per_rule[rule.id] = {
            "severity": rule.severity,
            "pattern": rule.pattern,
            "deferred": rule_deferred[rule.id],
            # a breach we escalated rather than asserted, never a silent miss
            "breaches_deferred": escalated,
            # breaches we neither asserted nor escalated -- the only true misses
            "fn_missed": counts.fn - escalated,
            "decided_support": decided_support,
            "recall_decided": round(counts.tp / decided_support, 6) if decided_support else None,
            **counts.to_dict(),
        }

    per_event = {}
    for event_id, pairs in per_event_pairs.items():
        counts = as_counts(pairs)
        per_event[event_id] = counts.to_dict()

    gold_violations = sum(verdict_matrix[VERDICT_VIOLATION].values())
    gold_clean = sum(verdict_matrix[VERDICT_CLEAN].values())
    false_clean = verdict_matrix[VERDICT_VIOLATION][VERDICT_CLEAN]
    false_alarm = verdict_matrix[VERDICT_CLEAN][VERDICT_VIOLATION]
    auto_decided = sum(
        verdict_matrix[g][p] for g in verdict_matrix for p in (VERDICT_CLEAN, VERDICT_VIOLATION)
    )
    n = len(samples)

    out: dict[str, Any] = {
        "corpus": {
            "n": n,
            "seed": seed,
            "digest": corpus_digest(samples),
            "split": sorted({s.split for s in samples}),
            "families": sorted({s.family for s in samples}),
            "noise_levels": sorted({s.noise_level for s in samples}),
            "scenarios": dict(sorted(scenario_counts.items())),
        },
        "verdict_matrix": verdict_matrix,
        "call_level": {
            "false_clean": false_clean,
            "false_clean_rate": round(false_clean / gold_violations, 6) if gold_violations else 0.0,
            "false_clean_ci95": [
                round(v, 6) for v in wilson_interval(false_clean, gold_violations)
            ],
            "false_alarm": false_alarm,
            "false_alarm_rate": round(false_alarm / gold_clean, 6) if gold_clean else 0.0,
            "deferral_rate": round(1 - auto_decided / n, 6),
            "breach_recall": round(
                (gold_violations - false_clean) / gold_violations, 6
            ) if gold_violations
            else 1.0,
        },
        "review": {
            "items": review_total,
            "items_per_call": round(review_total / n, 4),
            "precision": round(review_correct / review_total, 6) if review_total else 0.0,
        },
        "rules": per_rule,
        "events": per_event,
        "coverage_risk": coverage_risk_curve(call_conf, call_correct),
        "environment": environment(),
    }
    if extra:
        out["meta"] = dict(extra)
    return out


def _judged_turns(gold_turns: set[int], pred_turns: set[int]) -> set[int]:
    """Turn indices at which an event's detection is judged.

    Only turns where the event is truly present or was predicted are judged:
    scoring all negative turns would make precision a function of transcript
    length rather than of the detector.
    """
    return gold_turns | pred_turns


def _call_is_correct(sample: Sample, verdict: str) -> bool:
    return verdict == sample.gold_verdict


def evaluate_tier1(
    model: Tier1Model,
    samples: Sequence[Sample],
    *,
    max_turns: int = 20_000,
) -> dict[str, Any]:
    """Calibration and detection quality of the tier-1 model on held-out wording."""
    texts: list[str] = []
    labels: dict[str, list[bool]] = {e: [] for e in model.events}
    for sample in samples:
        per_turn = sample.turn_labels(model.events)
        for turn, gold in zip(sample.call.turns, per_turn):
            if len(texts) >= max_turns:
                break
            texts.append(turn.text)
            for event_id in model.events:
                labels[event_id].append(event_id in gold)
    if not texts:
        return {}
    matrix = model.predict(texts)
    out: dict[str, Any] = {"n_turns": len(texts), "events": {}}
    for j, event_id in enumerate(model.events):
        scores = [float(v) for v in matrix[:, j]]
        y = labels[event_id]
        thr = model.threshold(event_id)
        cal = calibration_report(scores, y).to_dict()
        pairs = [(bool(yi), s >= thr.hi) for s, yi in zip(scores, y)]
        counts = as_counts(pairs)
        out["events"][event_id] = {
            "positives": int(sum(y)),
            "threshold_lo": round(thr.lo, 6),
            "threshold_hi": round(thr.hi, 6),
            "confusion": counts.to_dict(),
            "calibration": {"brier": cal["brier"], "ece": cal["ece"], "bins": cal["bins"]},
        }
    return out


def calibrate_familiarity(
    policy: Policy,
    model: Tier1Model,
    *,
    n: int = 200,
    seed: int = 20261203,
    candidates: Sequence[float] = (0.45, 0.55, 0.65, 0.75, 0.80, 0.85, 0.90),
    max_deferral: float = 0.05,
) -> dict[str, Any]:
    """Choose the OOD gate threshold on *in-distribution* data only.

    The rule: take the most aggressive gate whose human-review load on familiar
    wording stays within ``max_deferral``. Selection never looks at the shifted
    corpus, so the shifted numbers reported afterwards are a genuine
    out-of-sample measurement rather than a tuned result.
    """
    from yubi_safety.detect.engine import DecisionPolicy, Detector
    from yubi_safety.eval.synth import generate_corpus

    corpus = generate_corpus(n, policy=policy, split="test", seed=seed, families=(0, 1))
    rows: list[dict[str, Any]] = []
    chosen = float(candidates[0])
    for threshold in candidates:
        auditor = Auditor(
            policy=policy,
            detector=Detector(
                policy, tier1=model, decisions=DecisionPolicy(min_familiarity=threshold)
            ),
        )
        deferred = false_clean = breaches = 0
        for sample in corpus:
            report, _ = auditor.audit(sample.call)
            deferred += report.verdict == VERDICT_REVIEW
            if sample.gold_verdict == VERDICT_VIOLATION:
                breaches += 1
                false_clean += report.verdict == VERDICT_CLEAN
        rate = deferred / len(corpus)
        rows.append(
            {
                "threshold": threshold,
                "in_wording_deferral": round(rate, 6),
                "in_wording_false_clean": false_clean,
                "breaches": breaches,
            }
        )
        if rate <= max_deferral:
            chosen = threshold
    return {
        "chosen_threshold": chosen,
        "budget": max_deferral,
        "selection_corpus": f"in_wording n={n} seed={seed}",
        "table": rows,
    }
