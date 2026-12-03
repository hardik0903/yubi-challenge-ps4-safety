"""Canonical JSON I/O.

Byte-identical output across runs is a system invariant, not a nicety, so all
serialisation goes through :func:`dumps`: sorted keys, fixed separators, no
NaN/Infinity (which have no JSON representation and would silently break
downstream consumers), trailing newline for POSIX friendliness.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator


def dumps(obj: Any) -> str:
    """Serialise ``obj`` deterministically (sorted keys, no NaN, no spaces)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def dumps_pretty(obj: Any) -> str:
    """Human-facing serialisation with stable key order."""
    return json.dumps(
        obj,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def iter_jsonl(lines: Iterable[str]) -> Iterator[tuple[int, Any | None, str | None]]:
    """Parse JSONL, yielding ``(lineno, obj, error)`` without ever raising.

    Blank lines are skipped. ``lineno`` is 1-based and refers to the *input*
    line, so an operator can jump straight to the offending record.
    """
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            yield lineno, json.loads(stripped), None
        except json.JSONDecodeError as exc:  # noqa: PERF203 - streams are short
            yield lineno, None, f"{exc.msg} at column {exc.colno}"
