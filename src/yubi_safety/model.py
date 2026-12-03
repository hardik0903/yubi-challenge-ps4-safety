"""Immutable value types for transcripts, detections and verdicts.

Two design commitments visible in this file:

1. **Frozen dataclasses with slots.** A transcript cannot be mutated after
   ingestion, so no downstream stage can "fix" a record and invalidate an
   earlier verdict. ``slots=True`` also cuts per-call allocation cost on the hot
   path (the 100k calls/day budget is ~1.16 calls/s average -- the real cost is
   the peak, not the mean).
2. **Turn order is authoritative, timestamps are advisory.** ASR pipelines emit
   non-monotonic timestamps and duplicate segments; we key all logic off the
   validated position, keep ``start_ms`` for reporting, and record whether the
   stamps looked monotonic instead of rejecting the call.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

from yubi_safety.errors import SchemaError
from yubi_safety.jsonio import dumps

__all__ = [
    "SEVERITY_ORDER",
    "SPEAKERS",
    "Call",
    "CallReport",
    "Flag",
    "Turn",
    "Violation",
    "VERDICT_CLEAN",
    "VERDICT_REVIEW",
    "VERDICT_VIOLATION",
]

SPEAKERS = ("agent", "customer", "system")
#: higher number == more severe; used for sorting and for "worst verdict wins"
SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}

VERDICT_CLEAN = "clean"
VERDICT_REVIEW = "review"
VERDICT_VIOLATION = "violation"

MAX_TURNS = 2_000
MAX_TEXT = 4_000
MAX_ID_LEN = 128


def _require_str(raw: Mapping[str, Any], key: str, *, maxlen: int, allow_empty: bool = False) -> str:
    if key not in raw:
        raise SchemaError(f"missing required field {key!r}")
    value = raw[key]
    if not isinstance(value, str):
        raise SchemaError(f"field {key!r} must be a string, got {type(value).__name__}")
    if not value.strip() and not allow_empty:
        raise SchemaError(f"field {key!r} must not be blank")
    if len(value) > maxlen:
        raise SchemaError(f"field {key!r} exceeds {maxlen} characters")
    return value


@dataclass(frozen=True, slots=True)
class Turn:
    """One utterance on the call."""

    index: int
    speaker: str
    text: str
    start_ms: int | None = None
    asr_conf: float | None = None

    def __post_init__(self) -> None:
        if self.speaker not in SPEAKERS:
            raise SchemaError(f"unknown speaker {self.speaker!r}; expected one of {SPEAKERS}")
        if self.index < 0:
            raise SchemaError("turn index must be >= 0")
        if not isinstance(self.text, str):
            raise SchemaError("turn text must be a string")
        if len(self.text) > MAX_TEXT:
            raise SchemaError(f"turn text exceeds {MAX_TEXT} characters")
        if self.start_ms is not None and self.start_ms < 0:
            raise SchemaError("start_ms must be >= 0")
        if self.asr_conf is not None and not 0.0 <= self.asr_conf <= 1.0:
            raise SchemaError("asr_conf must be within [0, 1]")

    @classmethod
    def from_raw(cls, position: int, raw: Any) -> "Turn":
        if not isinstance(raw, Mapping):
            raise SchemaError(f"turn {position} must be an object, got {type(raw).__name__}")
        declared = raw.get("index", position)
        if not isinstance(declared, int) or isinstance(declared, bool):
            raise SchemaError(f"turn {position}: 'index' must be an integer")
        if declared != position:
            raise SchemaError(
                f"turn {position}: declared index {declared} does not match position {position}"
            )
        start_ms = raw.get("start_ms")
        if start_ms is not None and not isinstance(start_ms, int):
            raise SchemaError(f"turn {position}: 'start_ms' must be an integer or null")
        conf = raw.get("asr_conf")
        if conf is not None and not isinstance(conf, (int, float)):
            raise SchemaError(f"turn {position}: 'asr_conf' must be a number or null")
        return cls(
            index=position,
            speaker=_require_str(raw, "speaker", maxlen=16),
            text=_require_str(raw, "text", maxlen=MAX_TEXT, allow_empty=True),
            start_ms=start_ms,
            asr_conf=None if conf is None else float(conf),
        )


@dataclass(frozen=True, slots=True)
class Call:
    """A complete transcript, already validated."""

    call_id: str
    agent_id: str
    turns: tuple[Turn, ...]
    policy_id: str | None = None
    meta: Mapping[str, str] = field(default_factory=dict)
    timestamps_monotonic: bool = True

    def __post_init__(self) -> None:
        if not self.call_id:
            raise SchemaError("call_id must not be empty")
        if len(self.turns) > MAX_TURNS:
            raise SchemaError(f"transcript exceeds {MAX_TURNS} turns")

    # -- derived views -----------------------------------------------------
    def turns_by(self, speaker: str) -> tuple[Turn, ...]:
        return tuple(t for t in self.turns if t.speaker == speaker)

    def fingerprint(self) -> str:
        """Stable content hash of the *semantic* payload (id + turns).

        Used by the idempotency ledger and the determinism test: two ingests of
        the same call must produce the same fingerprint even if transport
        metadata differs.
        """
        payload = dumps(
            {
                "call_id": self.call_id,
                "agent_id": self.agent_id,
                "policy_id": self.policy_id,
                "turns": [
                    [t.index, t.speaker, t.text, t.start_ms, t.asr_conf] for t in self.turns
                ],
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # -- ingestion ---------------------------------------------------------
    @classmethod
    def try_parse(cls, raw: Any) -> tuple["Call | None", list[str]]:
        """Parse one raw record. Never raises; returns ``(call, errors)``."""
        try:
            return cls.from_raw(raw), []
        except SchemaError as exc:
            return None, [str(exc)]

    @classmethod
    def from_raw(cls, raw: Any) -> "Call":
        if not isinstance(raw, Mapping):
            raise SchemaError(f"call record must be an object, got {type(raw).__name__}")
        call_id = _require_str(raw, "call_id", maxlen=MAX_ID_LEN)
        agent_id = _require_str(raw, "agent_id", maxlen=MAX_ID_LEN)
        policy_id = raw.get("policy_id")
        if policy_id is not None and not isinstance(policy_id, str):
            raise SchemaError("'policy_id' must be a string or null")
        turns_raw = raw.get("turns")
        if not isinstance(turns_raw, list):
            raise SchemaError("'turns' must be a list")
        turns = tuple(Turn.from_raw(i, t) for i, t in enumerate(turns_raw))
        meta_raw = raw.get("meta", {})
        if meta_raw is None:
            meta_raw = {}
        if not isinstance(meta_raw, Mapping):
            raise SchemaError("'meta' must be an object")
        meta = {str(k): str(v) for k, v in meta_raw.items()}
        stamps = [t.start_ms for t in turns if t.start_ms is not None]
        monotonic = all(a <= b for a, b in zip(stamps, stamps[1:]))
        return cls(
            call_id=call_id,
            agent_id=agent_id,
            turns=turns,
            policy_id=policy_id,
            meta=meta,
            timestamps_monotonic=monotonic,
        )


@dataclass(frozen=True, slots=True)
class Flag:
    """A detected atomic event occurrence."""

    event_id: str
    turn: int
    detector: str  # "tier0" | "tier1" | "tier2"
    confidence: float


@dataclass(frozen=True, slots=True)
class Violation:
    """A rule that the transcript provably breaks (or might break: see ``review``)."""

    rule_id: str
    policy_id: str
    severity: str
    turn: int
    detail: str
    evidence: tuple[int, ...]
    detector: str
    confidence: float

    def sort_key(self) -> tuple[int, str, int]:
        return (self.turn, self.rule_id, -len(self.evidence))


@dataclass(frozen=True, slots=True)
class CallReport:
    """Audit outcome for a single call. Contains no wall-clock data by design."""

    call_id: str
    agent_id: str
    policy_id: str
    verdict: str
    violations: tuple[Violation, ...] = ()
    flags: tuple[Flag, ...] = ()
    undetermined_rules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.verdict not in (VERDICT_CLEAN, VERDICT_REVIEW, VERDICT_VIOLATION):
            raise ValueError(f"invalid verdict {self.verdict!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "policy_id": self.policy_id,
            "verdict": self.verdict,
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity,
                    "turn": v.turn,
                    "detail": v.detail,
                    "evidence": list(v.evidence),
                    "detector": v.detector,
                    "confidence": round(v.confidence, 6),
                }
                for v in self.violations
            ],
            "flags": [
                {
                    "event_id": f.event_id,
                    "turn": f.turn,
                    "detector": f.detector,
                    "confidence": round(f.confidence, 6),
                }
                for f in self.flags
            ],
            "undetermined_rules": list(self.undetermined_rules),
        }
