"""The policy DSL must fail loudly and precisely on malformed documents.

A compliance control that silently does not exist is worse than no control:
the operator believes they are covered. Every rejection test below is a typo
class we have to survive in production review.
"""

from __future__ import annotations

import textwrap

import pytest

from yubi_safety.errors import PolicyError
from yubi_safety.policy.schema import Policy

BASE_EVENTS = """
events:
  - id: E_ONE
    speakers: [agent]
    any_of:
      - phrase: disclosure line
  - id: E_TWO
    speakers: [customer]
    any_of:
      - regex: "\\\\bstop\\\\b"
  - id: E_PAN
    any_of:
      - pii: [pan]
"""


def build(rules: str, events: str = BASE_EVENTS, extra: str = "") -> dict:
    return textwrap.dedent(
        f"""
policy_id: test_policy
version: 1
description: test
{extra}
{events}
rules:
{rules}
"""
    )


def load(rules: str, **kwargs) -> Policy:
    import yaml

    return Policy.from_dict(yaml.safe_load(build(rules, **kwargs)))


def test_minimal_policy_round_trips():
    policy = load(
        """
  - id: R_ONE
    pattern: precedence
    first: E_ONE
    then: E_TWO
    severity: critical
"""
    )
    assert policy.policy_id == "test_policy"
    assert policy.rule_ids() == ("R_ONE",)
    assert policy.event("E_PAN").any_of[0].kind == "pii"


def test_shipped_policy_is_valid(policy: Policy):
    assert len(policy.rules) == 8
    assert {r.id for r in policy.rules} == {
        "R01_DISCLOSE_BEFORE_PAYMENT_ASK",
        "R02_NO_GUARANTEE_CLAIM",
        "R03_NO_COERCIVE_LANGUAGE",
        "R04_ACK_DNC_WITHIN_2_TURNS",
        "R05_NEVER_SPEAK_CARD_NUMBER",
        "R06_NEVER_SPEAK_SSN",
        "R07_VERIFY_BEFORE_BALANCE",
        "R08_DISCLOSURE_REQUIRED_OUTBOUND",
    }


def test_unknown_rule_key_is_rejected():
    with pytest.raises(PolicyError, match="unknown key"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_ONE
    severity: high
    sevrity: critical
"""
        )


def test_misspelled_severity_is_rejected():
    with pytest.raises(PolicyError, match="severity"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_ONE
    severity: critcal
"""
        )


def test_unknown_event_reference_is_rejected():
    with pytest.raises(PolicyError, match="not a declared event"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_MISSING
    severity: high
"""
        )


def test_duplicate_rule_ids_are_rejected():
    with pytest.raises(PolicyError, match="duplicate rule id"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_ONE
    severity: high
  - id: R_ONE
    pattern: absence
    event: E_TWO
    severity: high
"""
        )


def test_duplicate_event_ids_are_rejected():
    events = BASE_EVENTS + """
  - id: E_ONE
    any_of:
      - phrase: duplicate
"""
    with pytest.raises(PolicyError, match="duplicate event id"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_ONE
    severity: high
""",
            events=events,
        )


def test_invalid_regex_is_rejected_at_load_time():
    events = """
events:
  - id: E_BAD
    any_of:
      - regex: "([unclosed"
"""
    with pytest.raises(PolicyError, match="invalid regex"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_BAD
    severity: high
""",
            events=events,
        )


def test_bounded_response_requires_positive_window():
    with pytest.raises(PolicyError, match="within_turns"):
        load(
            """
  - id: R_ONE
    pattern: bounded_response
    trigger: E_ONE
    response: E_TWO
    within_turns: 0
    severity: high
"""
        )


def test_chain_precedence_rejects_repeated_antecedent():
    with pytest.raises(PolicyError, match="repeated"):
        load(
            """
  - id: R_ONE
    pattern: chain_precedence
    sequence: [E_ONE, E_ONE]
    then: E_TWO
    severity: high
"""
        )


def test_chain_precedence_rejects_consequent_inside_sequence():
    with pytest.raises(PolicyError, match="consequent"):
        load(
            """
  - id: R_ONE
    pattern: chain_precedence
    sequence: [E_ONE, E_TWO]
    then: E_TWO
    severity: high
"""
        )


def test_match_spec_requires_exactly_one_matcher():
    events = """
events:
  - id: E_BOTH
    any_of:
      - phrase: one
        regex: two
"""
    with pytest.raises(PolicyError, match="exactly one"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_BOTH
    severity: high
""",
            events=events,
        )


def test_phrase_that_normalises_to_nothing_is_rejected():
    events = """
events:
  - id: E_EMPTY
    any_of:
      - phrase: "!!!"
"""
    with pytest.raises(PolicyError, match="normalises to nothing"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_EMPTY
    severity: high
""",
            events=events,
        )


def test_scope_is_parsed_and_applied():
    policy = load(
        """
  - id: R_SCOPED
    pattern: absence
    event: E_ONE
    severity: high
    scope:
      agents: [agent-01]
      meta:
        direction: outbound
"""
    )
    rule = policy.rules[0]
    assert rule.scope_agents == ("agent-01",)
    assert rule.applies_to("agent-01", {"direction": "outbound"})
    assert not rule.applies_to("agent-02", {"direction": "outbound"})
    assert not rule.applies_to("agent-01", {"direction": "inbound"})


def test_unknown_scope_key_is_rejected():
    with pytest.raises(PolicyError, match="unknown key"):
        load(
            """
  - id: R_ONE
    pattern: absence
    event: E_ONE
    severity: high
    scope:
      agnets: [agent-01]
"""
        )


def test_missing_file_raises_policy_error(tmp_path):
    with pytest.raises(PolicyError, match="not found"):
        Policy.load(tmp_path / "nope.yaml")


def test_rule_declares_every_event_it_reads(policy: Policy):
    declared = {e.id for e in policy.events}
    for rule in policy.rules:
        assert set(rule.events()) <= declared
        assert rule.events(), f"{rule.id} reads no events"
