"""Brute-force reference implementations used *only* by tests.

These are deliberately naive: exponential where the production monitor is
linear, written from the rule's English description rather than from the
monitor's code, and sharing no helper with it. Their only job is to disagree
with production if production is wrong.

If you find yourself "fixing" an oracle to match a failing production test, the
production code is almost certainly the thing that is wrong.
"""

from __future__ import annotations

from typing import Mapping, Sequence

Occurrences = Mapping[str, Sequence[int]]


def oracle_status(rule, occ: Occurrences, n_turns: int) -> str:
    """Two-valued ground truth for one rule on a *complete* event trace."""
    pattern = rule.pattern
    if pattern == "absence":
        return "violated" if occ.get(rule.event) else "satisfied"
    if pattern == "existence":
        return "satisfied" if occ.get(rule.event) else "violated"
    if pattern == "precedence":
        first = list(occ.get(rule.first, ()))
        for t in occ.get(rule.then, ()):
            if not any(f < t for f in first):  # strictly before
                return "violated"
        return "satisfied"
    if pattern == "bounded_response":
        k = rule.within_turns
        responses = list(occ.get(rule.response, ()))
        for t in occ.get(rule.trigger, ()):
            if not any(t < r <= t + k for r in responses):
                return "violated"
        return "satisfied"
    if pattern == "chain_precedence":
        seq = list(rule.sequence)
        for t in occ.get(rule.then, ()):
            if not _ordered_subsequence_exists(occ, seq, 0, -1, t):
                return "violated"
        return "satisfied"
    raise AssertionError(f"oracle has no case for {pattern!r}")


def _ordered_subsequence_exists(
    occ: Occurrences, seq: list[str], index: int, after: int, before: int
) -> bool:
    """Exhaustive search: is ``seq[index:]`` realisable in increasing order?"""
    if index == len(seq):
        return True
    for position in occ.get(seq[index], ()):
        if after < position < before and _ordered_subsequence_exists(
            occ, seq, index + 1, position, before
        ):
            return True
    return False


def brute_force_verdict(rule, turns_with_events: Sequence[frozenset[str]], n_turns: int) -> str:
    """Same as :func:`oracle_status` but from a per-turn event encoding.

    Provided as a second, structurally different reference: it converts the
    trace to the ``{event: [turns]}`` form itself, so a bug in the caller's
    encoding shows up as a disagreement.
    """
    occ: dict[str, list[int]] = {}
    for turn_index, events in enumerate(turns_with_events):
        for event_id in sorted(events):
            occ.setdefault(event_id, []).append(turn_index)
    return oracle_status(rule, occ, n_turns)
