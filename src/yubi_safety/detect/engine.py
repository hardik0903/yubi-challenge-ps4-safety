"""Tiered detection orchestration for one call.

Cost/quality ladder
-------------------
==========  ===============================================  ====================
tier        mechanism                                        marginal cost
==========  ===============================================  ====================
0           policy phrases, regexes, PII structure           ~microseconds/turn
1           calibrated char-ngram logistic model, batched     one matrix multiply
2           abstention band -> human review queue             a reviewer-minute
==========  ===============================================  ====================

The ladder is the whole cost argument: at 100k calls/day (mean 1.16 calls/s,
30x peak ~35 calls/s) tier 0 resolves the overwhelming majority of turns at
negligible cost, tier 1 fires only on turns tier 0 could not decide, and tier 2
is the small remainder -- which we can *size* before paying for it because the
band boundaries are explicit numbers.

Batch semantics
---------------
Tier-1 inference is batched over all candidate turns of a call (one
``predict`` call, not one per turn) because the per-call fixed cost of sklearn
``predict_proba`` dominates for short inputs. Results are identical to
per-turn scoring; only the number of numpy dispatches changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from yubi_safety.detect.tier0 import TurnMatch, _counts, match_turn
from yubi_safety.detect.tier1 import Tier1Model
from yubi_safety.model import Call, Flag
from yubi_safety.normalize import has_normalization_loss, redact_pii, tokenize
from yubi_safety.policy.schema import Policy

__all__ = [
    "DEFAULT_POLICY",
    "Decision",
    "DecisionPolicy",
    "DetectionBundle",
    "Detector",
    "ReviewItem",
]

HIT = "hit"
AMBIGUOUS = "ambiguous"
MISS = "miss"


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    """Operating points that are *not* owned by a trained model.

    ``tier0_band`` is how far below an event's own ``fuzzy`` threshold a match
    may fall and still be treated as ambiguous instead of clean. 0.15 means: a
    phrase match at ``fuzzy - 0.15`` is not asserted, but it does block a
    "clean" verdict.
    """

    tier0_band: float = 0.15
    tier0_floor: float = 0.50
    #: When set, turns whose vocabulary is less familiar than this to the
    #: training corpus cannot be *certified* by tier 1: the model may neither
    #: assert nor clear an event there, so the monitor returns "undetermined"
    #: and a human decides. ``None`` disables the gate.
    min_familiarity: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.tier0_band < 1.0:
            raise ValueError("tier0_band must be within (0, 1)")
        if not 0.0 < self.tier0_floor < 1.0:
            raise ValueError("tier0_floor must be within (0, 1)")
        if self.min_familiarity is not None and not 0.0 < self.min_familiarity <= 1.0:
            raise ValueError("min_familiarity must be within (0, 1] or None")


DEFAULT_POLICY = DecisionPolicy()


@dataclass(frozen=True, slots=True)
class Decision:
    event_id: str
    turn: int
    state: str
    score: float
    detector: str


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """One turn escalated to tier 2. Carries enough context to review blind."""

    call_id: str
    event_id: str
    turn: int
    score: float
    speaker: str
    text: str
    reason: str


@dataclass(frozen=True, slots=True)
class DetectionBundle:
    hits: Mapping[str, tuple[int, ...]]
    undetermined: Mapping[str, tuple[int, ...]]
    flags: tuple[Flag, ...]
    review: tuple[ReviewItem, ...]
    counts: Mapping[str, int] = field(default_factory=dict)

    def tier1_events(self) -> frozenset[str]:
        return frozenset(f.event_id for f in self.flags if f.detector == "tier1")


class Detector:
    """Two-tier detector bound to one policy document."""

    def __init__(
        self,
        policy: Policy,
        *,
        tier1: Tier1Model | None = None,
        decisions: DecisionPolicy = DEFAULT_POLICY,
        event_ids: Iterable[str] | None = None,
    ) -> None:
        self.policy = policy
        self.tier1 = tier1
        self.decisions = decisions
        wanted = set(event_ids) if event_ids is not None else {e.id for e in policy.events}
        self.events = tuple(e for e in policy.events if e.id in wanted)

    # -- per-event operating points ---------------------------------------
    def _bands(self, event_id: str, fuzzy: float) -> tuple[float, float]:
        """Return ``(lo, hi)`` for an event, preferring a trained model."""
        if self.tier1 is not None and self.tier1.enabled(event_id):
            t = self.tier1.threshold(event_id)
            return t.lo, t.hi
        lo = max(self.decisions.tier0_floor, fuzzy - self.decisions.tier0_band)
        return lo, fuzzy

    def detect(self, call: Call) -> DetectionBundle:
        turns = call.turns
        tokens: list[list[str]] = [tokenize(t.text) for t in turns]
        token_counts = [_counts(tk) for tk in tokens]
        hits: dict[str, tuple[int, ...]] = {s.id: () for s in self.events}
        undetermined: dict[str, tuple[int, ...]] = {s.id: () for s in self.events}
        flags: list[Flag] = []
        review: list[ReviewItem] = []
        counts = {"tier0_hits": 0, "tier1_hits": 0, "ambiguous": 0, "review_items": 0}

        # ---- tier 0: deterministic, exhaustive, cheap ---------------------
        tier0: dict[tuple[str, int], TurnMatch] = {}
        for spec in self.events:
            for turn in turns:
                if spec.speakers and turn.speaker not in spec.speakers:
                    continue
                match = match_turn(spec, turn, tokens[turn.index], token_counts[turn.index])
                if match is None:
                    continue
                tier0[(spec.id, turn.index)] = match
                if match.exact and match.score >= spec.fuzzy:
                    hits[spec.id] += (turn.index,)
                    flags.append(Flag(spec.id, turn.index, "tier0", 1.0))
                    counts["tier0_hits"] += 1

        # ---- tier 1: one batched inference for the whole call ------------
        familiarity: list[float] = [1.0] * len(turns)
        if self.tier1 is not None and self.decisions.min_familiarity is not None:
            familiarity = list(self.tier1.familiarity([t.text for t in turns]))

        # ---- flag non-English turns that lose all content in normalisation ----
        # These cannot be certified; mark every event on that turn undetermined
        # so the call goes to review instead of coming back clean.
        norm_loss: list[bool] = [has_normalization_loss(t.text) for t in turns]

        scores: dict[tuple[str, int], float] = {}
        if self.tier1 is not None:
            columns = {e: j for j, e in enumerate(self.tier1.events)}
            pending = [
                (spec.id, turn.index)
                for spec in self.events
                if spec.id in columns and self.tier1.enabled(spec.id)
                for turn in turns
                if turn.index not in hits[spec.id]
                and (not spec.speakers or turn.speaker in spec.speakers)
            ]
            if pending:
                matrix = self.tier1.predict([turns[i].text for _, i in pending])
                for row, (event_id, turn_index) in enumerate(pending):
                    scores[(event_id, turn_index)] = float(matrix[row, columns[event_id]])

        # ---- three-way decision ------------------------------------------
        for spec in self.events:
            lo, hi = self._bands(spec.id, spec.fuzzy)
            model_enabled = (
                self.tier1 is not None
                and spec.id in self.tier1.events
                and self.tier1.enabled(spec.id)
            )
            for turn in turns:
                idx = turn.index
                if idx in hits[spec.id]:
                    continue
                if spec.speakers and turn.speaker not in spec.speakers:
                    continue
                # Turn loses all content in normalisation (non-English text).
                # Cannot certify — route every event on this turn to review.
                if norm_loss[idx]:
                    undetermined[spec.id] += (idx,)
                    counts["ambiguous"] += 1
                    review.append(
                        ReviewItem(
                            call_id=call.call_id,
                            event_id=spec.id,
                            turn=idx,
                            score=0.0,
                            speaker=turn.speaker,
                            text=redact_pii(turn.text),
                            reason="unreadable script — normalisation loss",
                        )
                    )
                    continue
                t0 = tier0.get((spec.id, idx))
                t0_score = t0.score if t0 is not None else 0.0
                t1_score = scores.get((spec.id, idx), 0.0)

                threshold_fam = self.decisions.min_familiarity
                unfamiliar = (
                    model_enabled
                    and threshold_fam is not None
                    and familiarity[idx] < threshold_fam
                )

                if t0_score >= hi:
                    state, score, detector = HIT, t0_score, "tier0"
                elif model_enabled and not unfamiliar and t1_score >= hi:
                    state, score, detector = HIT, t1_score, "tier1"
                elif t0_score >= lo:
                    state, score, detector = AMBIGUOUS, t0_score, "tier0"
                elif unfamiliar:
                    # Unfamiliar wording: the model's opinion is not evidence.
                    state, score, detector = AMBIGUOUS, t1_score, "tier1_ood"
                elif model_enabled and t1_score >= lo:
                    state, score, detector = AMBIGUOUS, t1_score, "tier1"
                else:
                    continue

                if state == HIT:
                    hits[spec.id] += (idx,)
                    flags.append(Flag(spec.id, idx, detector, score))
                    counts["tier1_hits" if detector == "tier1" else "tier0_hits"] += 1
                else:
                    undetermined[spec.id] += (idx,)
                    counts["ambiguous"] += 1
                    review.append(
                        ReviewItem(
                            call_id=call.call_id,
                            event_id=spec.id,
                            turn=idx,
                            score=round(score, 6),
                            speaker=turn.speaker,
                            # never let a live PAN reach a human reviewer
                            text=redact_pii(turn.text),
                            reason=f"{detector} score {score:.3f} inside [{lo:.3f}, {hi:.3f})",
                        )
                    )

        counts["review_items"] = len(review)
        flags.sort(key=lambda f: (f.turn, f.event_id, -f.confidence))
        return DetectionBundle(
            hits={k: tuple(sorted(v)) for k, v in hits.items()},
            undetermined={k: tuple(sorted(v)) for k, v in undetermined.items()},
            flags=tuple(flags),
            review=tuple(sorted(review, key=lambda r: (r.turn, r.event_id))),
            counts=counts,
        )
