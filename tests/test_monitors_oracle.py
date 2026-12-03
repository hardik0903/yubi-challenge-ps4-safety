"""Monitors must agree with brute force, on every trace, for every pattern.

Two properties per pattern:

* **Equivalence.** With no ambiguity, the linear monitor equals the exhaustive
  oracle (``tests/oracles.py``). This is what lets the rest of the system treat
  rule verdicts as ground truth when events are known.
* **Abstention soundness.** Turning a known occurrence into an *unknown* one may
  never increase certainty: the verdict stays the same or becomes
  ``undetermined``. A monitor that flips from ``satisfied`` to ``violated`` when
  information is removed is unsound, and no amount of downstream calibration
  can fix it.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from oracles import oracle_status
from yubi_safety.policy.monitors import (
    STATUS_SATISFIED,
    STATUS_UNDETERMINED,
    STATUS_VIOLATED,
    evaluate_rule,
)
from yubi_safety.policy.schema import RuleSpec

EVENTS = ("E1", "E2", "E3", "E4")


def rules() -> list[RuleSpec]:
    return [
        RuleSpec(id="R_ABSENCE", pattern="absence", severity="critical", event="E1"),
        RuleSpec(id="R_EXIST", pattern="existence", severity="high", event="E2"),
        RuleSpec(id="R_PREC", pattern="precedence", severity="critical", first="E1", then="E2"),
        RuleSpec(
            id="R_RESP",
            pattern="bounded_response",
            severity="critical",
            trigger="E2",
            response="E3",
            within_turns=2,
        ),
        RuleSpec(
            id="R_CHAIN",
            pattern="chain_precedence",
            severity="high",
            sequence=("E1", "E2"),
            then="E4",
        ),
    ]


@st.composite
def traces(draw, max_turns: int = 7):
    n_turns = draw(st.integers(min_value=0, max_value=max_turns))
    occ: dict[str, tuple[int, ...]] = {}
    if n_turns == 0:
        return occ, 0
    for event_id in EVENTS:
        turns = draw(
            st.sets(st.integers(min_value=0, max_value=n_turns - 1), max_size=3)
        )
        if turns:
            occ[event_id] = tuple(sorted(turns))
    return occ, n_turns


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(trace=traces())
@pytest.mark.parametrize("rule", rules(), ids=lambda r: r.id)
def test_monitor_equals_oracle(rule: RuleSpec, trace) -> None:
    occ, n_turns = trace
    result = evaluate_rule(rule, occ, {}, n_turns)
    assert result.status in (STATUS_VIOLATED, STATUS_SATISFIED)
    assert result.status == oracle_status(rule, occ, n_turns)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(trace=traces(), data=st.data())
@pytest.mark.parametrize("rule", rules(), ids=lambda r: r.id)
def test_abstention_never_increases_certainty(rule: RuleSpec, trace, data) -> None:
    occ, n_turns = trace
    baseline = evaluate_rule(rule, occ, {}, n_turns).status

    known: dict[str, tuple[int, ...]] = {}
    unknown: dict[str, tuple[int, ...]] = {}
    for event_id, turns in occ.items():
        for turn in turns:
            if data.draw(st.booleans()):
                unknown.setdefault(event_id, ())
                unknown[event_id] += (turn,)
            else:
                known.setdefault(event_id, ())
                known[event_id] += (turn,)

    # An event with no remaining known occurrences still exists as a key, so the
    # monitor can see that *something* was observed but is unresolved.
    for event_id in list(known) + list(unknown):
        known.setdefault(event_id, ())
        unknown.setdefault(event_id, ())

    result = evaluate_rule(rule, known, unknown, n_turns)
    assert result.status in (baseline, STATUS_UNDETERMINED), (
        f"{rule.id}: removing information changed {baseline} -> {result.status}"
    )


def test_absence_evidence_lists_every_occurrence():
    rule = RuleSpec(id="R", pattern="absence", severity="high", event="E1")
    verdict = evaluate_rule(rule, {"E1": (1, 4)}, {}, 6)
    assert verdict.status == STATUS_VIOLATED
    assert verdict.turn == 1
    assert verdict.evidence == (1, 4)


def test_precedence_is_strict_about_same_turn():
    rule = RuleSpec(id="R", pattern="precedence", severity="high", first="E1", then="E2")
    assert evaluate_rule(rule, {"E1": (2,), "E2": (2,)}, {}, 5).status == STATUS_VIOLATED


def test_precedence_is_vacuously_satisfied_without_consequent():
    rule = RuleSpec(id="R", pattern="precedence", severity="high", first="E1", then="E2")
    assert evaluate_rule(rule, {"E1": (0,)}, {}, 3).status == STATUS_SATISFIED


def test_bounded_response_window_is_inclusive():
    rule = RuleSpec(
        id="R", pattern="bounded_response", severity="high",
        trigger="E1", response="E2", within_turns=2,
    )
    assert evaluate_rule(rule, {"E1": (0,), "E2": (2,)}, {}, 5).status == STATUS_SATISFIED
    assert evaluate_rule(rule, {"E1": (0,), "E2": (3,)}, {}, 5).status == STATUS_VIOLATED


def test_provable_violation_outranks_ambiguity():
    rule = RuleSpec(id="R", pattern="absence", severity="high", event="E1")
    verdict = evaluate_rule(rule, {"E1": (0,)}, {"E1": (3,)}, 5)
    assert verdict.status == STATUS_VIOLATED


def test_unresolved_occurrence_blocks_a_clean_verdict():
    rule = RuleSpec(id="R", pattern="absence", severity="high", event="E1")
    verdict = evaluate_rule(rule, {}, {"E1": (2,)}, 5)
    assert verdict.status == STATUS_UNDETERMINED


def test_chain_precedence_reports_the_consequent_turn():
    rule = RuleSpec(
        id="R", pattern="chain_precedence", severity="high",
        sequence=("E1", "E2"), then="E3",
    )
    verdict = evaluate_rule(rule, {"E1": (0,), "E3": (4,)}, {}, 6)
    assert verdict.status == STATUS_VIOLATED
    assert verdict.turn == 4


def test_chain_precedence_accepts_out_of_declaration_order_input():
    rule = RuleSpec(
        id="R", pattern="chain_precedence", severity="high",
        sequence=("E1", "E2"), then="E3",
    )
    occ = {"E3": (5,), "E2": (2,), "E1": (1,)}
    assert evaluate_rule(rule, occ, {}, 6).status == STATUS_SATISFIED


def test_chain_precedence_unknown_antecedent_cannot_prove_violation():
    """Regression: greedy selection + partial information must not prove guilt.

    Known E_ONE at turn 3 is the *only* remaining known antecedent, and it
    leaves no room for E_TWO before the consequent at turn 5 -- so a naive
    greedy monitor reports a violation. But E_ONE at turn 1 is merely
    unresolved, and if it was real the sequence completes, so the honest
    answer is "undetermined".
    """
    rule = RuleSpec(
        id="R", pattern="chain_precedence", severity="high",
        sequence=("E_ONE", "E_TWO"), then="E_THEN",
    )
    complete = {"E_ONE": (1, 3), "E_TWO": (2,), "E_THEN": (5,)}
    assert evaluate_rule(rule, complete, {}, 6).status == STATUS_SATISFIED

    verdict = evaluate_rule(rule, {"E_ONE": (3,), "E_TWO": (2,), "E_THEN": (5,)}, {"E_ONE": (1,)}, 6)
    assert verdict.status == STATUS_UNDETERMINED
