"""Single-call audit: detection -> exact monitors -> verdict.

The verdict function is deliberately tiny and total (every call gets exactly one
verdict). Two rules encode the safety posture:

1. **A provable breach wins.** If any rule is ``violated``, the call is a
   violation, even if ten other rules are ambiguous.
2. **Silence is not innocence.** "clean" is emitted *only* when every in-scope
   rule is provably satisfied. Anything else becomes ``review``, and the caller
   is told which rules are open (``undetermined_rules``) so a reviewer knows
   what to look at, rather than re-reading the whole call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping

from yubi_safety.detect.engine import DetectionBundle, Detector
from yubi_safety.model import (
    VERDICT_CLEAN,
    VERDICT_REVIEW,
    VERDICT_VIOLATION,
    Call,
    CallReport,
    Violation,
)
from yubi_safety.policy.monitors import (
    STATUS_SATISFIED,
    STATUS_UNDETERMINED,
    STATUS_VIOLATED,
    RuleResult,
    evaluate_policy,
)
from yubi_safety.policy.schema import Policy

__all__ = ["Auditor", "audit_call", "verdict_for"]


def verdict_for(results: Iterable[RuleResult]) -> str:
    """Collapse rule statuses into a call verdict (violation > review > clean)."""
    verdict = VERDICT_CLEAN
    for result in results:
        if result.status == STATUS_VIOLATED:
            return VERDICT_VIOLATION
        if result.status == STATUS_UNDETERMINED:
            verdict = VERDICT_REVIEW
    return verdict


def _evidence_detector(results: Iterable[RuleResult], tier1_events: frozenset[str]) -> str:
    for result in results:
        if result.status != STATUS_SATISFIED:
            return "tier1" if any(e in tier1_events for e in result.evidence) else "tier0"
    return "tier0"


@dataclass
class Auditor:
    """Binds a policy, a detector and (optionally) a tier-1 model together."""

    policy: Policy
    detector: Detector

    def __post_init__(self) -> None:
        if self.detector.policy.policy_id != self.policy.policy_id:
            raise ValueError("detector is bound to a different policy document")

    def detect(self, call: Call) -> DetectionBundle:
        return self.detector.detect(call)

    def audit(self, call: Call) -> tuple[CallReport, DetectionBundle]:
        bundle = self.detector.detect(call)
        report = self._report(call, bundle)
        return report, bundle

    def _report(self, call: Call, bundle: DetectionBundle) -> CallReport:
        results = evaluate_policy(
            self.policy,
            bundle.hits,
            bundle.undetermined,
            len(call.turns),
            agent_id=call.agent_id,
            meta=call.meta,
        )
        tier1_events = bundle.tier1_events()
        violations: list[Violation] = []
        for result in results:
            if result.status != STATUS_VIOLATED:
                continue
            violations.append(
                Violation(
                    rule_id=result.rule_id,
                    policy_id=self.policy.policy_id,
                    severity=result.severity,
                    turn=result.turn,
                    detail=result.detail,
                    evidence=result.evidence,
                    detector=_evidence_detector((result,), tier1_events),
                    confidence=_confidence(bundle, result),
                )
            )
        violations.sort(key=lambda v: v.sort_key())
        undetermined = tuple(
            sorted(r.rule_id for r in results if r.status == STATUS_UNDETERMINED)
        )
        return CallReport(
            call_id=call.call_id,
            agent_id=call.agent_id,
            policy_id=self.policy.policy_id,
            verdict=verdict_for(results),
            violations=tuple(violations),
            flags=bundle.flags,
            undetermined_rules=undetermined,
        )

    def audit_many(self, calls: Iterable[Call]) -> Iterator[tuple[CallReport, DetectionBundle]]:
        for call in calls:
            yield self.audit(call)


def _confidence(bundle: DetectionBundle, result: RuleResult) -> float:
    """Confidence of a violation = weakest supporting flag on its evidence turns.

    Rationale: a rule is only as trustworthy as its least certain witness, so
    we report the minimum rather than an average that could hide a weak link.
    """
    relevant = [
        f.confidence
        for f in bundle.flags
        if f.turn in result.evidence
    ]
    return round(min(relevant), 6) if relevant else 1.0


def audit_call(call: Call, policy: Policy, detector: Detector) -> CallReport:
    """Convenience wrapper for a one-off audit."""
    return Auditor(policy=policy, detector=detector).audit(call)[0]
