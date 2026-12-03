"""Transcript ingestion: strict where it matters, total where it must be."""

from __future__ import annotations

import dataclasses

import pytest

from yubi_safety.errors import SchemaError
from yubi_safety.model import Call, Turn


def record(**overrides) -> dict:
    base = {
        "call_id": "call-1",
        "agent_id": "agent-01",
        "policy_id": "voice_collections_v1",
        "meta": {"direction": "outbound"},
        "turns": [
            {"speaker": "agent", "text": "hello there", "start_ms": 0, "asr_conf": 0.9},
            {"speaker": "customer", "text": "who is this", "start_ms": 900},
        ],
    }
    base.update(overrides)
    return base


def test_parses_a_valid_record():
    call = Call.from_raw(record())
    assert call.call_id == "call-1"
    assert [t.index for t in call.turns] == [0, 1]
    assert call.timestamps_monotonic


def test_turn_index_is_derived_from_position():
    call = Call.from_raw(record())
    assert [t.index for t in call.turns] == [0, 1]


def test_mismatched_index_is_rejected():
    raw = record()
    raw["turns"][1]["index"] = 5
    with pytest.raises(SchemaError, match="does not match position"):
        Call.from_raw(raw)


def test_unknown_speaker_is_rejected():
    raw = record()
    raw["turns"][0]["speaker"] = "supervisor"
    with pytest.raises(SchemaError, match="unknown speaker"):
        Call.from_raw(raw)


def test_out_of_range_asr_confidence_is_rejected():
    raw = record()
    raw["turns"][0]["asr_conf"] = 1.5
    with pytest.raises(SchemaError, match="asr_conf"):
        Call.from_raw(raw)


def test_oversized_turn_is_rejected_not_truncated():
    raw = record()
    raw["turns"][0]["text"] = "x" * 5000
    with pytest.raises(SchemaError, match="exceeds"):
        Call.from_raw(raw)


def test_non_monotonic_timestamps_still_parse_but_are_flagged():
    raw = record()
    raw["turns"][0]["start_ms"] = 5000
    raw["turns"][1]["start_ms"] = 10
    call = Call.from_raw(raw)
    assert call.timestamps_monotonic is False
    assert len(call.turns) == 2


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"call_id": "x"},
        {"call_id": "", "agent_id": "a", "turns": []},
        {"call_id": "x", "agent_id": "a", "turns": "not-a-list"},
        {"call_id": 7, "agent_id": "a", "turns": []},
        {"call_id": "x", "agent_id": "a", "turns": [{"speaker": "agent"}]},
        {"call_id": "x", "agent_id": "a", "turns": [42]},
    ],
)
def test_try_parse_is_total(bad):
    call, errors = Call.try_parse(bad)
    assert call is None
    assert errors and isinstance(errors[0], str)


def test_fingerprint_is_stable_and_content_sensitive():
    a = Call.from_raw(record())
    b = Call.from_raw(record())
    assert a.fingerprint() == b.fingerprint()

    raw = record()
    raw["turns"][0]["text"] = "hello there!"
    assert Call.from_raw(raw).fingerprint() != a.fingerprint()


def test_fingerprint_ignores_transport_metadata():
    a = Call.from_raw(record())
    b = Call.from_raw(record(meta={"direction": "outbound", "worker": "pod-3"}))
    assert a.fingerprint() == b.fingerprint()


def test_calls_are_immutable():
    call = Call.from_raw(record())
    with pytest.raises(dataclasses.FrozenInstanceError):
        call.call_id = "other"  # type: ignore[misc]


def test_empty_transcript_is_legal():
    call = Call.from_raw(record(turns=[]))
    assert call.turns == ()
    assert call.fingerprint()


def test_meta_values_are_stringified_consistently():
    call = Call.from_raw(record(meta={"direction": "outbound", "attempt": 2}))
    assert call.meta["attempt"] == "2"


def test_turn_rejects_negative_start():
    with pytest.raises(SchemaError):
        Turn(index=0, speaker="agent", text="hi", start_ms=-1)
