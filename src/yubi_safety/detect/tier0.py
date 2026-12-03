"""Tier 0: deterministic, explainable matching.

Every tier-0 decision is reproducible bit-for-bit from the transcript and the
policy document. That is the property that lets us claim *provable* violations:
if tier 0 fires, no model was involved.

Three matcher families, all evaluated per turn:

* ``phrase`` -- fuzzy token-sequence match. Bounded token edit distance absorbs
  ASR substitutions ("recorded" -> "recording") without a model. The threshold
  lives in the policy (``fuzzy``), so tightening it is a data change.
* ``regex``   -- applied to the normalised text, never the raw text, so policy
  authors do not have to defend against case/punctuation variants.
* ``pii``     -- structural: Luhn-checked card runs, SSN shapes, emails, phone
  numbers. Structure is a stronger signal than phrasing; a spoken PAN is a
  violation regardless of the sentence around it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from yubi_safety.model import Turn
from yubi_safety.normalize import (
    find_pii,
    luhn_ok,
    phrase_score,
    speaking_digits_text,
    spoken_digit_runs,
    tokenize,
)
from yubi_safety.policy.schema import EventSpec, MatchSpec

__all__ = ["TurnMatch", "match_turn"]

#: below this ASR confidence a *fuzzy* (non-exact) match is not trusted
ASR_FLOOR = 0.60


def _counts(tokens: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


@dataclass(frozen=True, slots=True)
class TurnMatch:
    """Best tier-0 match for one (event, turn) pair."""

    score: float
    exact: bool  # True only for a byte-token-exact phrase or a structural hit


def _score_matcher(
    matcher: MatchSpec,
    text: str,
    tokens: Sequence[str],
    token_counts: Mapping[str, int],
    norm: str,
) -> tuple[float, bool]:
    if matcher.kind == "phrase":
        # Candidate gate. phrase_score only accepts windows within max_edits of
        # the needle, which implies at least min_overlap *positional* token
        # matches, hence at least min_overlap shared tokens counted with
        # multiplicity. Testing that first turns the common case (no shared
        # vocabulary) into one pass over the needle instead of a Levenshtein
        # sweep over every window.
        overlap = sum(min(n, token_counts.get(tok, 0)) for tok, n in matcher.token_counts)
        if overlap < matcher.min_overlap:
            return 0.0, False
        score = phrase_score(tokens, matcher.tokens)
        return score, score == 1.0
    if matcher.kind == "regex":
        assert matcher.regex is not None
        if matcher.regex.search(norm):
            return 1.0, True
        return 0.0, False
    # Disfluencies are stripped first: "123 uh 45 6789" is the same national
    # ID as "123 45 6789", and a failure to see that is a false negative on a
    # critical control.
    hits = find_pii(speaking_digits_text(text), kinds=matcher.pii)
    if hits:
        return 1.0, True
    if "pan" in matcher.pii:
        # A card number read aloud one digit at a time defeats any digit regex.
        # Collapsing digit-word runs restores the structure, and Luhn keeps the
        # false-positive rate down: a random 16-digit run passes ~10% of the
        # time, an arbitrary spoken sequence almost never does.
        if any(luhn_ok(run) for run in spoken_digit_runs(tokens)):
            return 1.0, True
    return 0.0, False


def match_turn(
    spec: EventSpec,
    turn: Turn,
    tokens: Sequence[str] | None = None,
    token_counts: Mapping[str, int] | None = None,
) -> TurnMatch | None:
    """Return the best tier-0 match of ``spec`` on ``turn``, or ``None``.

    ``None`` means "tier 0 has nothing to say", which is different from a
    low score: it lets the caller skip tier 1 only when it has a positive
    deterministic hit.

    ``tokens`` may be passed pre-tokenised to avoid re-normalising the same
    turn once per event (the hot path scans every event against every turn).
    """
    if spec.speakers and turn.speaker not in spec.speakers:
        return None
    if not turn.text:
        return None
    if tokens is None:
        tokens = tokenize(turn.text)
    if not tokens:
        return None
    if token_counts is None:
        token_counts = _counts(tokens)
    norm = " ".join(tokens)

    best: TurnMatch | None = None
    for matcher in spec.any_of:
        score, exact = _score_matcher(matcher, turn.text, tokens, token_counts, norm)
        if score <= 0.0:
            continue
        if not exact and turn.asr_conf is not None and turn.asr_conf < ASR_FLOOR:
            # A near-match on a badly transcribed turn is evidence, not proof:
            # demote it so the engine routes it to review instead of asserting.
            score = min(score, spec.fuzzy - 1e-6)
            exact = False
        candidate = TurnMatch(score=score, exact=exact)
        if best is None or candidate.score > best.score or (candidate.exact and not best.exact):
            best = candidate
    return best
