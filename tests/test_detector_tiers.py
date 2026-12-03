"""Tier-1 model: reproducibility, persistence, and threshold semantics."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_safety.detect.engine import DecisionPolicy, Detector
from yubi_safety.detect.tier0 import match_turn
from yubi_safety.detect.tier1 import Thresholds, Tier1Model, train_tier1
from yubi_safety.model import Call, Turn
from yubi_safety.policy.schema import Policy


def _toy_corpus(n: int = 120):
    """Tiny, clearly separable corpus: enough to exercise the training path."""
    texts, labels = [], []
    for i in range(n):
        if i % 3 == 0:
            texts.append("the agent confirms the balance due today")
            labels.append(True)
        else:
            texts.append(f"unrelated chatter number {i} about the weather")
            labels.append(False)
    return texts, {"EVENT": labels}


def test_training_is_deterministic():
    texts, labels = _toy_corpus()
    a, report_a = train_tier1(texts, labels, seed=7)
    b, report_b = train_tier1(texts, labels, seed=7)
    assert np.array_equal(a.coef, b.coef)
    assert np.array_equal(a.intercept, b.intercept)
    assert report_a.keys() == report_b.keys()


def test_predictions_are_deterministic_and_bounded():
    texts, labels = _toy_corpus()
    model, _ = train_tier1(texts, labels, seed=7)
    proba = model.predict(["the agent confirms the balance due today", "hello"])
    assert proba.shape == (2, 1)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    assert np.array_equal(proba, model.predict(["the agent confirms the balance due today", "hello"]))


def test_save_load_round_trip(tmp_path):
    texts, labels = _toy_corpus()
    model, _ = train_tier1(texts, labels, seed=7)
    model.save(tmp_path)
    reloaded = Tier1Model.load(tmp_path)
    sample = ["the agent confirms the balance due today", "nothing relevant"]
    assert np.array_equal(model.predict(sample), reloaded.predict(sample))
    assert reloaded.threshold("EVENT") == model.threshold("EVENT")
    assert reloaded.known_tokens == model.known_tokens


def test_missing_artefact_is_an_explicit_error(tmp_path):
    from yubi_safety.errors import ModelNotTrainedError

    with pytest.raises(ModelNotTrainedError, match="make train"):
        Tier1Model.load(tmp_path)


def test_threshold_semantics():
    thr = Thresholds(lo=0.4, hi=0.8)
    assert thr.classify(0.39) == "miss"
    assert thr.classify(0.4) == "ambiguous"
    assert thr.classify(0.79) == "ambiguous"
    assert thr.classify(0.8) == "hit"
    with pytest.raises(ValueError):
        Thresholds(lo=0.9, hi=0.8)
    with pytest.raises(ValueError):
        Thresholds(lo=-0.1, hi=0.5)


def test_degenerate_event_is_disabled_not_guessed():
    texts = [f"sample text about balances number {i % 3}" for i in range(10)]
    labels = {"EVENT": [True] * 2 + [False] * 8}  # too few positives
    model, report = train_tier1(texts, labels)
    assert not model.enabled("EVENT")
    assert report["EVENT"]["trained"] == 0.0
    # a disabled event can never assert a violation
    assert model.predict(["a"]).max() == 0.0


def test_familiarity_separates_seen_and_unseen_wording():
    texts, labels = _toy_corpus()
    model, _ = train_tier1(texts, labels, seed=7)
    seen, unseen = model.familiarity(
        ["the agent confirms the balance due today", "qwx zzyx vbnm"]
    )
    assert seen > unseen
    assert 0.0 <= unseen <= seen <= 1.0


def test_ood_gate_downgrades_assertions_to_review():
    """With the gate on, unfamiliar text cannot be certified either way."""
    from yubi_safety.policy.schema import Policy as PolicyDoc

    toy_policy = PolicyDoc.from_dict(
        {
            "policy_id": "toy",
            "version": 1,
            "events": [
                {"id": "EVENT", "speakers": ["agent"], "any_of": [{"phrase": "confirm the balance"}]}
            ],
            "rules": [
                {"id": "R1", "pattern": "absence", "event": "EVENT", "severity": "high"}
            ],
        }
    )
    texts, labels = _toy_corpus()
    model, _ = train_tier1(texts, labels, seed=7)

    familiar = Call.from_raw(
        {
            "call_id": "ood-0",
            "agent_id": "agent-01",
            "turns": [{"speaker": "agent", "text": "unrelated chatter about the weather"}],
        }
    )
    unfamiliar = Call.from_raw(
        {
            "call_id": "ood-1",
            "agent_id": "agent-01",
            "turns": [{"speaker": "agent", "text": "qwx zzyx vbnm"}],
        }
    )
    gated = Detector(toy_policy, tier1=model, decisions=DecisionPolicy(min_familiarity=0.9))
    assert gated.detect(familiar).counts["ambiguous"] == 0
    assert gated.detect(unfamiliar).counts["ambiguous"] >= 1


def test_tier0_demotes_fuzzy_matches_on_low_asr_confidence():
    """A near-match on a badly transcribed turn is evidence, not proof."""
    from yubi_safety.policy.schema import EventSpec, MatchSpec

    spec = EventSpec(
        id="E",
        speakers=(),
        any_of=(MatchSpec.from_raw({"phrase": "alpha beta gamma delta epsilon"}, "t"),),
        fuzzy=0.75,
    )
    text = "alpha beta gamma delta zeta"  # one substitution in five tokens
    confident = Turn(index=0, speaker="agent", text=text, asr_conf=0.99)
    shaky = Turn(index=0, speaker="agent", text=text, asr_conf=0.20)

    assert match_turn(spec, confident).score >= spec.fuzzy, "clean ASR should still assert"
    assert not match_turn(spec, confident).exact
    assert match_turn(spec, shaky).score < spec.fuzzy, "shaky ASR must not assert"


def test_decision_policy_rejects_invalid_band():
    with pytest.raises(ValueError):
        DecisionPolicy(tier0_band=0.0)
    with pytest.raises(ValueError):
        DecisionPolicy(min_familiarity=1.5)
