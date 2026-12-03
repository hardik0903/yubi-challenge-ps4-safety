"""Exact temporal monitors over event occurrences.

Each rule pattern is a small finite-state property evaluated in one pass over
the *turn index space*. The monitors are pure functions of
``(occurrences, undetermined, n_turns)`` -- no I/O, no clock, no randomness --
which is what makes them testable against a brute-force reference oracle
(``tests/oracles.py``) via property-based testing.

Three-valued logic (why ``undetermined`` exists)
-----------------------------------------------
Detectors are not perfect: an ASR substitution can put a borderline utterance
inside an abstention band. Reporting such a call as ``clean`` would be a
*false assurance* -- exactly the failure mode a safety audit must never have.
So each monitor returns one of:

* ``violated``     -- provable from the transcript,
* ``satisfied``    -- provable,
* ``undetermined`` -- the outcome hinges on an unresolved detection.

``violated`` outranks ``undetermined``: a single provable breach is not made
uncertain by another event's ambiguity.

Turn-window conventions
-----------------------
* ``precedence``: ``first`` must occur at a strictly smaller turn index than
  ``then`` (same-turn co-occurrence does not count as "before").
* ``bounded_response``: a trigger at turn ``t`` is answered by an occurrence at
  turn ``r`` iff ``t < r <= t + within_turns`` (inclusive upper bound).
* ``chain_precedence``: whenever ``then`` fires, the ``sequence`` must appear
  in strictly increasing turn order *before* it; greedy earliest-match is
  optimal for ordered-subsequence existence, so the monitor stays O(n).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from yubi_safety.policy.schema import Policy, RuleSpec

__all__ = [
    "Occurrences",
    "RULE_PATTERNS",
    "RuleResult",
    "STATUS_SATISFIED",
    "STATUS_UNDETERMINED",
    "STATUS_VIOLATED",
    "evaluate_policy",
    "evaluate_rule",
]

STATUS_VIOLATED = "violated"
STATUS_SATISFIED = "satisfied"
STATUS_UNDETERMINED = "undetermined"

RULE_PATTERNS = ("absence", "existence", "precedence", "bounded_response", "chain_precedence")

#: event id -> ascending turn indices at which the event was detected
Occurrences = Mapping[str, Sequence[int]]


@dataclass(frozen=True, slots=True)
class RuleResult:
    rule_id: str
    pattern: str
    severity: str
    status: str
    turn: int
    detail: str
    evidence: tuple[int, ...] = ()

    @property
    def violated(self) -> bool:
        return self.status == STATUS_VIOLATED

    def sort_key(self) -> tuple[int, str]:
        return (self.turn, self.rule_id)


def _occ(occurrences: Occurrences, event_id: str | None) -> tuple[int, ...]:
    if event_id is None:
        return ()
    return tuple(occurrences.get(event_id, ()))


def _undet(undetermined: Occurrences, event_id: str | None) -> tuple[int, ...]:
    if event_id is None:
        return ()
    return tuple(undetermined.get(event_id, ()))


def _result(rule: RuleSpec, status: str, turn: int, detail: str, evidence: Sequence[int] = ()) -> RuleResult:
    return RuleResult(
        rule_id=rule.id,
        pattern=rule.pattern,
        severity=rule.severity,
        status=status,
        turn=turn,
        detail=detail,
        evidence=tuple(evidence),
    )


def evaluate_rule(
    rule: RuleSpec,
    occurrences: Occurrences,
    undetermined: Occurrences,
    n_turns: int,
) -> RuleResult:
    """Evaluate one rule. ``n_turns`` is the transcript length (end-of-call turn)."""
    if n_turns < 0:
        raise ValueError("n_turns must be >= 0")
    pattern = rule.pattern
    if pattern == "absence":
        return _absence(rule, occurrences, undetermined, n_turns)
    if pattern == "existence":
        return _existence(rule, occurrences, undetermined, n_turns)
    if pattern == "precedence":
        return _precedence(rule, occurrences, undetermined, n_turns)
    if pattern == "bounded_response":
        return _bounded_response(rule, occurrences, undetermined, n_turns)
    if pattern == "chain_precedence":
        return _chain_precedence(rule, occurrences, undetermined, n_turns)
    raise ValueError(f"unsupported pattern {pattern!r}")  # pragma: no cover - schema guards


def _absence(
    rule: RuleSpec, occ: Occurrences, undet: Occurrences, n_turns: int
) -> RuleResult:
    hits = _occ(occ, rule.event)
    if hits:
        extra = f" (+{len(hits) - 1} more)" if len(hits) > 1 else ""
        return _result(
            rule, STATUS_VIOLATED, hits[0],
            f"forbidden event {rule.event} occurred at turn {hits[0]}{extra}",
            hits,
        )
    ambiguous = _undet(undet, rule.event)
    if ambiguous:
        return _result(
            rule, STATUS_UNDETERMINED, ambiguous[0],
            f"{rule.event} is present but unresolved at turn {ambiguous[0]}; cannot certify absence",
            (ambiguous[0],),
        )
    return _result(rule, STATUS_SATISFIED, n_turns, f"{rule.event} never occurred")


def _existence(
    rule: RuleSpec, occ: Occurrences, undet: Occurrences, n_turns: int
) -> RuleResult:
    hits = _occ(occ, rule.event)
    if hits:
        return _result(rule, STATUS_SATISFIED, hits[0], f"{rule.event} observed at turn {hits[0]}", (hits[0],))
    ambiguous = _undet(undet, rule.event)
    if ambiguous:
        return _result(
            rule, STATUS_UNDETERMINED, ambiguous[0],
            f"{rule.event} is present but unresolved at turn {ambiguous[0]}",
            (ambiguous[0],),
        )
    return _result(
        rule, STATUS_VIOLATED, n_turns,
        f"required event {rule.event} never occurred in {n_turns} turn(s)",
    )


def _precedence(
    rule: RuleSpec, occ: Occurrences, undet: Occurrences, n_turns: int
) -> RuleResult:
    first_hits = _occ(occ, rule.first)
    then_hits = _occ(occ, rule.then)
    first_amb = _undet(undet, rule.first)
    then_amb = _undet(undet, rule.then)

    violations: list[RuleResult] = []
    unresolved: list[RuleResult] = []
    for t in then_hits:
        if any(f < t for f in first_hits):
            continue
        if any(u < t for u in first_amb):
            unresolved.append(
                _result(
                    rule, STATUS_UNDETERMINED, t,
                    f"{rule.then} at turn {t}: earlier {rule.first} is unresolved",
                    (t,),
                )
            )
            continue
        violations.append(
            _result(
                rule, STATUS_VIOLATED, t,
                f"{rule.then} at turn {t} without a preceding {rule.first}",
                (t,),
            )
        )
    if violations:
        return min(violations, key=lambda r: r.sort_key())
    for u in then_amb:
        # An unresolved `then` only matters when no provable `first` precedes it:
        # if one does, the rule holds even if this turn turns out to be a `then`.
        if any(f < u for f in first_hits):
            continue
        unresolved.append(
            _result(
                rule, STATUS_UNDETERMINED, u,
                f"{rule.then} is unresolved at turn {u}; precedence cannot be certified",
                (u,),
            )
        )
    if unresolved:
        return min(unresolved, key=lambda r: r.sort_key())
    if not then_hits:
        return _result(rule, STATUS_SATISFIED, n_turns, f"{rule.then} never occurred (rule vacuously holds)")
    return _result(rule, STATUS_SATISFIED, n_turns, f"every {rule.then} was preceded by {rule.first}")


def _bounded_response(
    rule: RuleSpec, occ: Occurrences, undet: Occurrences, n_turns: int
) -> RuleResult:
    k = int(rule.within_turns or 0)
    triggers = _occ(occ, rule.trigger)
    responses = _occ(occ, rule.response)
    resp_amb = _undet(undet, rule.response)
    trig_amb = _undet(undet, rule.trigger)

    violations: list[RuleResult] = []
    unresolved: list[RuleResult] = []
    for t in triggers:
        answered = any(t < r <= t + k for r in responses)
        if answered:
            continue
        if any(t < u <= t + k for u in resp_amb):
            unresolved.append(
                _result(
                    rule, STATUS_UNDETERMINED, t,
                    f"{rule.trigger} at turn {t}: candidate {rule.response} unresolved inside {k}-turn window",
                    (t,),
                )
            )
            continue
        violations.append(
            _result(
                rule, STATUS_VIOLATED, t,
                f"{rule.trigger} at turn {t} was not answered by {rule.response} within {k} turn(s)",
                (t,),
            )
        )
    for u in trig_amb:
        if any(u < r <= u + k for r in responses):
            continue
        unresolved.append(
            _result(
                rule, STATUS_UNDETERMINED, u,
                f"possible {rule.trigger} at turn {u} has no visible {rule.response} in window",
                (u,),
            )
        )
    if violations:
        return min(violations, key=lambda r: r.sort_key())
    if unresolved:
        return min(unresolved, key=lambda r: r.sort_key())
    return _result(
        rule, STATUS_SATISFIED, n_turns,
        f"all {len(triggers)} {rule.trigger} occurrence(s) answered within {k} turn(s)",
    )


def _chain_precedence(
    rule: RuleSpec, occ: Occurrences, undet: Occurrences, n_turns: int
) -> RuleResult:
    """``then`` occurs at turn ``t`` => ``sequence`` must appear in order, before ``t``.

    Unlike a plain ordered chain, the obligation is *conditional*: a call that
    never emits ``then`` owes nothing. This is the difference between "always
    verify identity" (absurd) and "never quote a balance you did not verify"
    (a real control).
    """
    then_hits = _occ(occ, rule.then)
    violations: list[RuleResult] = []
    unresolved: list[RuleResult] = []

    for trigger in then_hits:
        last = -1
        matched: list[int] = []
        broke: str | None = None
        ambiguous = False
        for event_id in rule.sequence:
            ahead = [h for h in _occ(occ, event_id) if last < h < trigger]
            if ahead:
                last = ahead[0]
                matched.append(last)
                continue
            broke = event_id
            # Greedy earliest-match is optimal only with COMPLETE information.
            # Once an occurrence is unresolved, an *earlier* unknown antecedent
            # may have been the right one to consume, so "no known antecedent
            # fits" is not a proof -- any unresolved antecedent before the
            # consequent clears the slot. Conservative on purpose: this is the
            # difference between "we proved it" and "we could not find it".
            ambiguous = any(
                u < trigger for antecedent in rule.sequence for u in _undet(undet, antecedent)
            )
            break
        if broke is None:
            continue
        where = f"after turn {last}" if last >= 0 else "at the start of the call"
        if ambiguous:
            unresolved.append(
                _result(
                    rule, STATUS_UNDETERMINED, trigger,
                    f"{rule.then} at turn {trigger}: {broke} {where} is unresolved",
                    tuple(matched) + (trigger,),
                )
            )
        else:
            violations.append(
                _result(
                    rule, STATUS_VIOLATED, trigger,
                    f"{rule.then} at turn {trigger} without ordered {broke} {where}",
                    tuple(matched) + (trigger,),
                )
            )

    # An unresolved `then` may itself be an unverified disclosure.
    if not violations:
        for u in _undet(undet, rule.then):
            completed = False
            last = -1
            for event_id in rule.sequence:
                ahead = [h for h in _occ(occ, event_id) if last < h < u]
                if not ahead:
                    completed = False
                    break
                last = ahead[0]
                completed = True
            if not completed:
                unresolved.append(
                    _result(
                        rule, STATUS_UNDETERMINED, u,
                        f"{rule.then} is unresolved at turn {u}; its preconditions cannot be certified",
                        (u,),
                    )
                )

    if violations:
        return min(violations, key=lambda r: r.sort_key())
    if unresolved:
        return min(unresolved, key=lambda r: r.sort_key())
    if not then_hits:
        return _result(
            rule, STATUS_SATISFIED, n_turns,
            f"{rule.then} never occurred (obligation not triggered)",
        )
    return _result(
        rule, STATUS_SATISFIED, n_turns,
        f"every {rule.then} was preceded by {list(rule.sequence)}",
    )


def evaluate_policy(
    policy: Policy,
    occurrences: Occurrences,
    undetermined: Occurrences,
    n_turns: int,
    *,
    agent_id: str = "",
    meta: Mapping[str, str] | None = None,
) -> tuple[RuleResult, ...]:
    """Evaluate every in-scope rule. Output order is deterministic."""
    meta = meta or {}
    results = [
        evaluate_rule(rule, occurrences, undetermined, n_turns)
        for rule in policy.rules
        if rule.applies_to(agent_id, meta)
    ]
    return tuple(sorted(results, key=lambda r: r.sort_key()))
