"""The policy DSL: a small, strict, declarative language for call compliance.

Why a DSL instead of Python rules
---------------------------------
Compliance rules are *data*: they change weekly, they are owned by a risk team
that does not ship code, and every change must be reviewable in a diff. A YAML
document that is validated on load also gives us something a Python predicate
cannot: a *closed* set of temporal patterns, each with an exact automaton and a
brute-force reference implementation, so the monitor can be property-tested for
equivalence instead of trusted.

Two layers, deliberately separated
----------------------------------
* ``events`` -- *atomic* things that may or may not have been said. Detecting
  them is a statistical problem (ASR noise, paraphrase, obfuscation).
* ``rules`` -- *temporal* relationships between events. Evaluating them is an
  exact, decidable problem over a finite trace.

Keeping the two apart means detection error is measurable while rule
enforcement is provable. It also means a new acoustic artefact only ever
touches the detector layer.

Strictness
----------
Unknown keys are hard errors. A typo such as ``severity: critcal`` silently
disabling a control is exactly the class of failure a compliance system must
not have.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from yubi_safety.errors import PolicyError
from yubi_safety.model import SEVERITY_ORDER, SPEAKERS
from yubi_safety.normalize import normalize, tokenize

__all__ = ["EventSpec", "MatchSpec", "Policy", "RuleSpec"]

_ID_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_PII_KINDS = ("pan", "ssn", "email", "phone")
_RULE_PATTERNS = (
    "absence",
    "existence",
    "precedence",
    "bounded_response",
    "chain_precedence",
)

#: allowed keys per rule pattern -> makes the DSL closed and reviewable
_RULE_KEYS: dict[str, set[str]] = {
    "absence": {"id", "pattern", "event", "severity", "description", "remediation", "scope"},
    "existence": {"id", "pattern", "event", "severity", "description", "remediation", "scope"},
    "precedence": {
        "id", "pattern", "first", "then", "severity", "description", "remediation", "scope",
    },
    "bounded_response": {
        "id", "pattern", "trigger", "response", "within_turns",
        "severity", "description", "remediation", "scope",
    },
    "chain_precedence": {
        "id", "pattern", "sequence", "then",
        "severity", "description", "remediation", "scope",
    },
}

_MATCH_KEYS = {"phrase", "regex", "pii"}


def _err(msg: str, path: str) -> PolicyError:
    return PolicyError(f"{path}: {msg}")


def _check_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise _err(f"identifier {value!r} must match {_ID_RE.pattern}", path)
    return value


def _require(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise _err(f"missing required key {key!r}", path)
    return mapping[key]


def _reject_unknown(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise _err(f"unknown key(s) {unknown}; allowed: {sorted(allowed)}", path)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MatchSpec:
    """One lexical/structural matcher.

    Exactly one of ``phrase``/``regex``/``pii`` is set per entry of ``any_of``.
    A phrase is stored already tokenised so the hot path never re-normalises a
    constant.
    """

    kind: str  # "phrase" | "regex" | "pii"
    phrase: str = ""
    tokens: tuple[str, ...] = ()
    #: precomputed set of ``tokens`` for the O(1) candidate gate in tier 0
    token_set: frozenset[str] = frozenset()
    #: token multiplicities as ``((token, count), ...)``. A plain set would
    #: under-count repeated words ("no no no" shares one distinct type with a
    #: window that really contains three), making the gate unsound.
    token_counts: tuple[tuple[str, int], ...] = ()
    #: minimum number of needle tokens a window must share, implied by the
    #: edit-distance cap in ``phrase_score`` -- a sound pre-filter, not a hack
    min_overlap: int = 0
    regex: re.Pattern[str] | None = None
    pii: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, raw: Any, path: str) -> "MatchSpec":
        if not isinstance(raw, Mapping):
            raise _err(f"matcher must be a mapping, got {type(raw).__name__}", path)
        _reject_unknown(raw, _MATCH_KEYS, path)
        present = [k for k in _MATCH_KEYS if k in raw]
        if len(present) != 1:
            raise _err(f"matcher must set exactly one of {sorted(_MATCH_KEYS)}", path)
        kind = present[0]
        value = raw[kind]
        if kind == "phrase":
            if not isinstance(value, str):
                raise _err("phrase must be a string", path)
            tokens = tuple(tokenize(value))
            if not tokens:
                raise _err(f"phrase {value!r} normalises to nothing", path)
            max_edits = max(1, len(tokens) // 4)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            return cls(
                kind="phrase",
                phrase=normalize(value),
                tokens=tokens,
                token_set=frozenset(tokens),
                token_counts=tuple(sorted(counts.items())),
                min_overlap=max(1, len(tokens) - max_edits),
            )
        if kind == "regex":
            if not isinstance(value, str):
                raise _err("regex must be a string", path)
            try:
                compiled = re.compile(value, re.IGNORECASE)
            except re.error as exc:
                raise _err(f"invalid regex {value!r}: {exc}", path) from exc
            return cls(kind="regex", regex=compiled)
        kinds = value
        if not isinstance(kinds, list) or not kinds:
            raise _err("pii must be a non-empty list", path)
        bad = [k for k in kinds if k not in _PII_KINDS]
        if bad:
            raise _err(f"unknown pii kind(s) {bad}; allowed {list(_PII_KINDS)}", path)
        return cls(kind="pii", pii=tuple(sorted(kinds)))


@dataclass(frozen=True, slots=True)
class EventSpec:
    """An atomic, detectable event type (e.g. AGENT_PAYMENT_ASK)."""

    id: str
    speakers: tuple[str, ...]  # empty == any speaker
    any_of: tuple[MatchSpec, ...]
    fuzzy: float  # tier-0 minimum token similarity for phrase matchers

    @classmethod
    def from_raw(cls, raw: Any, path: str) -> "EventSpec":
        if not isinstance(raw, Mapping):
            raise _err("event must be a mapping", path)
        _reject_unknown(raw, {"id", "speakers", "any_of", "fuzzy"}, path)
        event_id = _check_id(_require(raw, "id", path), f"{path}.id")
        path = f"{path}[{event_id}]"
        speakers = raw.get("speakers", [])
        if not isinstance(speakers, list) or any(s not in SPEAKERS for s in speakers):
            raise _err(f"speakers must be a list drawn from {list(SPEAKERS)}", path)
        any_of = _require(raw, "any_of", path)
        if not isinstance(any_of, list) or not any_of:
            raise _err("any_of must be a non-empty list", path)
        matchers = tuple(
            MatchSpec.from_raw(m, f"{path}.any_of[{i}]") for i, m in enumerate(any_of)
        )
        fuzzy = raw.get("fuzzy", 0.9)
        if not isinstance(fuzzy, (int, float)) or not 0.5 <= float(fuzzy) <= 1.0:
            raise _err("fuzzy must be a number within [0.5, 1.0]", path)
        return cls(
            id=event_id,
            speakers=tuple(sorted(set(speakers))),
            any_of=matchers,
            fuzzy=float(fuzzy),
        )


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuleSpec:
    """One temporal constraint over events."""

    id: str
    pattern: str
    severity: str
    event: str | None = None
    first: str | None = None
    then: str | None = None
    trigger: str | None = None
    response: str | None = None
    within_turns: int | None = None
    #: ordered antecedents for ``chain_precedence``
    sequence: tuple[str, ...] = ()
    description: str = ""
    remediation: str = ""
    scope_agents: tuple[str, ...] = ()
    scope_meta: tuple[tuple[str, str], ...] = ()

    def events(self) -> tuple[str, ...]:
        """Every event id this rule reads (sorted, deduplicated)."""
        if self.pattern in ("absence", "existence"):
            return (self.event,)  # type: ignore[return-value]
        if self.pattern == "precedence":
            return tuple(sorted({self.first, self.then}))  # type: ignore[arg-type]
        if self.pattern == "bounded_response":
            return tuple(sorted({self.trigger, self.response}))  # type: ignore[arg-type]
        # chain_precedence: the ordered antecedents plus the consequent
        return tuple(sorted(set(self.sequence) | {self.then}))  # type: ignore[arg-type]

    def applies_to(self, agent_id: str, meta: Mapping[str, str]) -> bool:
        if self.scope_agents and agent_id not in self.scope_agents:
            return False
        return all(meta.get(k) == v for k, v in self.scope_meta)

    @classmethod
    def from_raw(cls, raw: Any, path: str, events: set[str]) -> "RuleSpec":
        if not isinstance(raw, Mapping):
            raise _err("rule must be a mapping", path)
        pattern = _require(raw, "pattern", path)
        if pattern not in _RULE_PATTERNS:
            raise _err(f"unknown pattern {pattern!r}; allowed {list(_RULE_PATTERNS)}", path)
        _reject_unknown(raw, _RULE_KEYS[pattern], path)
        rule_id = _check_id(_require(raw, "id", path), f"{path}.id")
        path = f"{path}[{rule_id}]"
        severity = _require(raw, "severity", path)
        if severity not in SEVERITY_ORDER:
            raise _err(f"severity {severity!r} not in {sorted(SEVERITY_ORDER)}", path)

        def event_ref(key: str) -> str:
            name = _require(raw, key, path)
            if name not in events:
                raise _err(f"{key}={name!r} is not a declared event", path)
            return name

        scope = raw.get("scope", {})
        if not isinstance(scope, Mapping):
            raise _err("scope must be a mapping", path)
        _reject_unknown(scope, {"agents", "meta"}, f"{path}.scope")
        agents = scope.get("agents", [])
        if not isinstance(agents, list) or any(not isinstance(a, str) for a in agents):
            raise _err("scope.agents must be a list of strings", path)
        meta_scope = scope.get("meta", {})
        if not isinstance(meta_scope, Mapping):
            raise _err("scope.meta must be a mapping", path)

        kwargs: dict[str, Any] = {
            "id": rule_id,
            "pattern": pattern,
            "severity": severity,
            "description": str(raw.get("description", "")),
            "remediation": str(raw.get("remediation", "")),
            "scope_agents": tuple(sorted(set(agents))),
            "scope_meta": tuple(sorted((str(k), str(v)) for k, v in meta_scope.items())),
        }
        if pattern in ("absence", "existence"):
            kwargs["event"] = event_ref("event")
        elif pattern == "precedence":
            kwargs["first"] = event_ref("first")
            kwargs["then"] = event_ref("then")
            if kwargs["first"] == kwargs["then"]:
                raise _err("first and then must be different events", path)
        elif pattern == "bounded_response":
            kwargs["trigger"] = event_ref("trigger")
            kwargs["response"] = event_ref("response")
            within = _require(raw, "within_turns", path)
            if not isinstance(within, int) or isinstance(within, bool) or within < 1:
                raise _err("within_turns must be an integer >= 1", path)
            kwargs["within_turns"] = within
        else:  # chain_precedence
            seq = _require(raw, "sequence", path)
            if not isinstance(seq, list) or not seq:
                raise _err("sequence must be a non-empty list", path)
            resolved = []
            for i, name in enumerate(seq):
                if name not in events:
                    raise _err(f"sequence[{i}]={name!r} is not a declared event", path)
                resolved.append(name)
            if len(set(resolved)) != len(resolved):
                raise _err(f"sequence has repeated events: {resolved}", path)
            kwargs["sequence"] = tuple(resolved)
            kwargs["then"] = event_ref("then")
            if kwargs["then"] in resolved:
                raise _err("the consequent cannot also appear in the sequence", path)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Policy:
    """A validated, immutable policy document."""

    policy_id: str
    version: int
    description: str
    events: tuple[EventSpec, ...]
    rules: tuple[RuleSpec, ...]
    _events_by_id: Mapping[str, EventSpec] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for rule in self.rules:
            missing = [e for e in rule.events() if e not in self._events_by_id]
            if missing:
                raise PolicyError(f"rule {rule.id}: unknown event(s) {missing}")

    def event(self, event_id: str) -> EventSpec:
        return self._events_by_id[event_id]

    def rule_ids(self) -> tuple[str, ...]:
        return tuple(r.id for r in self.rules)

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: Any) -> "Policy":
        if not isinstance(raw, Mapping):
            raise PolicyError("policy must be a mapping")
        _reject_unknown(raw, {"policy_id", "version", "description", "events", "rules"}, "policy")
        policy_id = _require(raw, "policy_id", "policy")
        if not isinstance(policy_id, str) or not re.match(r"^[a-z][a-z0-9_]{1,63}$", policy_id):
            raise _err("policy_id must be lower_snake_case", "policy")
        version = _require(raw, "version", "policy")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise _err("version must be an integer >= 1", "policy")
        events_raw = _require(raw, "events", "policy")
        if not isinstance(events_raw, list) or not events_raw:
            raise _err("events must be a non-empty list", "policy")
        events = tuple(
            EventSpec.from_raw(e, f"events[{i}]") for i, e in enumerate(events_raw)
        )
        ids = [e.id for e in events]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise _err(f"duplicate event id(s) {dupes}", "policy")
        rules_raw = _require(raw, "rules", "policy")
        if not isinstance(rules_raw, list) or not rules_raw:
            raise _err("rules must be a non-empty list", "policy")
        rules = tuple(
            RuleSpec.from_raw(r, f"rules[{i}]", set(ids)) for i, r in enumerate(rules_raw)
        )
        rule_ids = [r.id for r in rules]
        if len(set(rule_ids)) != len(rule_ids):
            dupes = sorted({i for i in rule_ids if rule_ids.count(i) > 1})
            raise _err(f"duplicate rule id(s) {dupes}", "policy")
        return cls(
            policy_id=policy_id,
            version=version,
            description=str(raw.get("description", "")),
            events=events,
            rules=rules,
            _events_by_id={e.id: e for e in events},
        )

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        p = Path(path)
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise PolicyError(f"policy file not found: {p}") from exc
        except yaml.YAMLError as exc:
            raise PolicyError(f"{p}: invalid YAML: {exc}") from exc
        return cls.from_dict(raw)
