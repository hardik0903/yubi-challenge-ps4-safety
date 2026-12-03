"""The benchmark data must be reproducible, correctly labelled, and non-trivial.

A generator bug here silently invalidates every number in SUBMISSION.md, so the
properties tested are the ones that would make the evaluation flattering rather
than true: leaked wording, a mislabelled clean call, or an out-of-wording track
that tier 0 can already solve (which would make the "shift" cosmetic).
"""

from __future__ import annotations

import pytest

from yubi_safety.detect.engine import Detector
from yubi_safety.eval.synth import (
    FAMILIES,
    WORDS,
    corpus_digest,
    generate_corpus,
    scenario_names,
)
from yubi_safety.normalize import find_pii
from yubi_safety.policy.schema import Policy


@pytest.fixture(scope="module")
def corpus(policy: Policy):
    return generate_corpus(120, policy=policy, split="test", seed=424242)


def test_same_seed_same_corpus(policy):
    a = generate_corpus(25, policy=policy, split="test", seed=99)
    b = generate_corpus(25, policy=policy, split="test", seed=99)
    assert corpus_digest(a) == corpus_digest(b)
    assert [s.to_record() for s in a] == [s.to_record() for s in b]


def test_different_seed_different_corpus(policy):
    a = generate_corpus(25, policy=policy, split="test", seed=1)
    b = generate_corpus(25, policy=policy, split="test", seed=2)
    assert corpus_digest(a) != corpus_digest(b)


def test_wording_families_are_disjoint_between_splits():
    assert set(FAMILIES["train"]).isdisjoint(FAMILIES["test"])


def test_every_wording_family_is_distinct_from_the_policy_lexicon(policy: Policy):
    """The corpus must not quote the policy back at the detector."""
    policy_text = " ".join(
        matcher.phrase for event in policy.events for matcher in event.any_of if matcher.kind == "phrase"
    )
    for event_id, families in WORDS.items():
        for family, phrases in families.items():
            for phrase in phrases:
                assert phrase not in policy_text, (
                    f"{event_id} family {family} reuses policy wording: {phrase!r}"
                )


def test_clean_scenarios_are_labelled_clean(corpus):
    for sample in corpus:
        if sample.scenario.startswith("clean_") or sample.scenario == "empty_call":
            assert sample.gold_verdict == "clean", sample.scenario


def test_violation_scenarios_are_labelled_violations(corpus):
    for sample in corpus:
        if sample.scenario.startswith("violation_"):
            assert sample.gold_verdict == "violation", sample.scenario


def test_all_scenarios_are_reachable(corpus):
    seen = {sample.scenario for sample in corpus}
    assert seen == set(scenario_names())


def test_noise_never_invents_structural_pii(corpus):
    for sample in corpus:
        declared = set(sample.gold_events)
        if {"ANY_PAN", "ANY_SSN"} & declared:
            continue
        for turn in sample.call.turns:
            assert find_pii(turn.text, kinds=("pan", "ssn")) == [], turn.text


def test_generated_calls_are_valid_under_the_ingestion_schema(corpus):
    from yubi_safety.model import Call

    for sample in corpus:
        again = Call.from_raw(sample.to_record())
        assert again.fingerprint() == sample.call.fingerprint()


def test_every_policy_event_is_exercised(policy, corpus):
    """An event no scenario produces can never be evaluated -- dead control."""
    covered = set()
    for sample in corpus:
        covered |= set(sample.gold_events)
    assert {event.id for event in policy.events} <= covered


def test_out_of_wording_track_is_not_solvable_by_lexicon_alone(policy: Policy):
    """Anti-self-deception: the shifted track must actually be hard for tier 0.

    If a future lexicon edit made tier 0 solve the out-of-wording corpus, the
    headline "generalisation" claim would become a tautology. This test fails
    loudly in that case.
    """
    corpus = generate_corpus(120, policy=policy, split="test", seed=7, families=None)
    detector = Detector(policy)  # tier 0 only
    hits = 0
    for sample in corpus:
        bundle = detector.detect(sample.call)
        hits += sum(len(v) for v in bundle.hits.values())
    assert hits < sum(len(s.gold_events) for s in corpus), (
        "tier 0 detected every gold event in the out-of-wording corpus; "
        "the shift is no longer meaningful"
    )
