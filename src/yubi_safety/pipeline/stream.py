"""Streaming audit executor: bounded queue, partitioned workers, idempotency.

Why this shape
--------------
The workload is *embarrassingly parallel per call* and *stateful per call id*:
an at-least-once transport (S3 event notifications, Kafka, a retrying producer)
will hand us the same call twice, and a compliance report that counts a breach
twice is a wrong report. So the pipeline separates the two concerns:

* **Ingestion is single-threaded and ordered.** Deduplication lives here, which
  makes "did we already audit this call?" a deterministic function of input
  order instead of a race between workers.
* **Auditing is parallel and stateless.** Workers own no shared mutable state,
  so the number of workers cannot change any verdict.

Backpressure is a feature: the queue blocks the producer rather than growing
without bound, so memory is O(workers + queue_size) regardless of input size.
That is the difference between a 3-minute demo and a system that survives a
backfill of 100k calls.

Determinism boundary
--------------------
*Reports* are deterministic: results carry the input index and are re-sorted
before being returned. *Metrics* are not (wall clock, queue waits) and are kept
in a separate structure -- never mixed into the audited artefact.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from yubi_safety.model import Call, CallReport
from yubi_safety.pipeline.audit import Auditor

__all__ = ["Ledger", "StreamResult", "StreamStats", "percentiles", "run_stream"]


def percentiles(samples: Sequence[float], points: Sequence[float] = (0.5, 0.9, 0.99)) -> dict[str, float]:
    """Nearest-rank percentiles. Deterministic, no interpolation, no numpy."""
    if not samples:
        return {f"p{int(p * 100)}": 0.0 for p in points}
    ordered = sorted(samples)
    n = len(ordered)
    out: dict[str, float] = {}
    for p in points:
        # nearest-rank: smallest value whose rank covers ceil(p * n) samples
        rank = math.ceil(p * n) if p > 0 else 1
        rank = min(n, max(1, rank))
        out[f"p{int(p * 100)}"] = float(ordered[rank - 1])
    return out


class Ledger:
    """Bounded, in-memory idempotency ledger keyed by ``call_id``.

    ``fingerprint`` distinguishes a *retry* (same id, same content -> ignored)
    from a *conflict* (same id, different content -> rejected and counted; we
    never silently pick a winner, because either choice could hide a breach).
    """

    def __init__(self, max_entries: int = 1_000_000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._seen: dict[str, str] = {}
        self.max_entries = max_entries
        self.evictions = 0

    def check(self, call_id: str, fingerprint: str) -> str:
        """Return ``"new"``, ``"duplicate"`` or ``"conflict"``."""
        existing = self._seen.get(call_id)
        if existing is None:
            if len(self._seen) >= self.max_entries:
                # Bound memory: forget the oldest insertions (dicts keep order).
                for key in list(self._seen)[: self.max_entries // 10 or 1]:
                    del self._seen[key]
                    self.evictions += 1
            self._seen[call_id] = fingerprint
            return "new"
        return "duplicate" if existing == fingerprint else "conflict"

    def __len__(self) -> int:
        return len(self._seen)


@dataclass
class StreamStats:
    calls_in: int = 0
    calls_audited: int = 0
    parse_errors: int = 0
    duplicates: int = 0
    conflicts: int = 0
    queue_waits: int = 0
    deadline_exceeded: int = 0
    tier0_hits: int = 0
    tier1_hits: int = 0
    ambiguous: int = 0
    review_items: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        lat = percentiles(self.latencies_ms)
        mean = sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0
        return {
            "calls_in": self.calls_in,
            "calls_audited": self.calls_audited,
            "parse_errors": self.parse_errors,
            "duplicates": self.duplicates,
            "conflicts": self.conflicts,
            "queue_waits": self.queue_waits,
            "deadline_exceeded": self.deadline_exceeded,
            "tier0_hits": self.tier0_hits,
            "tier1_hits": self.tier1_hits,
            "ambiguous": self.ambiguous,
            "review_items": self.review_items,
            "latency_ms": {
                "mean": round(mean, 4),
                "p50": round(lat["p50"], 4),
                "p90": round(lat["p90"], 4),
                "p99": round(lat["p99"], 4),
                "max": round(max(self.latencies_ms), 4) if self.latencies_ms else 0.0,
                "n": len(self.latencies_ms),
            },
            "wall_s": round(self.wall_s, 4),
            "throughput_calls_per_s": round(self.calls_audited / self.wall_s, 3) if self.wall_s > 0 else 0.0,
        }


@dataclass
class StreamResult:
    reports: list[CallReport]
    stats: StreamStats
    errors: list[tuple[int, str]]
    reviews: list[Any] = field(default_factory=list)

    def verdict_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for report in self.reports:
            counts[report.verdict] = counts.get(report.verdict, 0) + 1
        return dict(sorted(counts.items()))


def run_stream(
    records: Iterable[Any],
    auditor: Auditor,
    *,
    workers: int = 4,
    queue_size: int = 256,
    deadline_ms: float | None = None,
    ledger: Ledger | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> StreamResult:
    """Audit ``records`` concurrently with bounded memory.

    ``records`` is consumed by exactly one producer thread; workers only touch
    their own call. Output order is the input order of *accepted* records, so
    two runs over the same input produce identical ``reports``.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if queue_size < 1:
        raise ValueError("queue_size must be >= 1")
    ledger = ledger if ledger is not None else Ledger()
    stats = StreamStats()
    errors: list[tuple[int, str]] = []
    results: list[tuple[int, CallReport]] = []
    reviews: list[Any] = []

    work: queue.Queue[tuple[int, Call] | None] = queue.Queue(maxsize=queue_size)
    lock = threading.Lock()
    failure: list[BaseException] = []

    def worker() -> None:
        while True:
            item = work.get()
            try:
                if item is None:
                    return
                index, call = item
                started = clock()
                try:
                    report, bundle = auditor.audit(call)
                except Exception as exc:  # noqa: BLE001 - surfaced after join
                    with lock:
                        failure.append(exc)
                    return
                elapsed_ms = (clock() - started) * 1000.0
                with lock:
                    results.append((index, report))
                    reviews.extend(bundle.review)
                    stats.calls_audited += 1
                    stats.latencies_ms.append(elapsed_ms)
                    stats.tier0_hits += bundle.counts.get("tier0_hits", 0)
                    stats.tier1_hits += bundle.counts.get("tier1_hits", 0)
                    stats.ambiguous += bundle.counts.get("ambiguous", 0)
                    stats.review_items += bundle.counts.get("review_items", 0)
                    if deadline_ms is not None and elapsed_ms > deadline_ms:
                        stats.deadline_exceeded += 1
            finally:
                work.task_done()

    threads = [threading.Thread(target=worker, name=f"audit-{i}", daemon=True) for i in range(workers)]
    for thread in threads:
        thread.start()

    started_wall = clock()
    try:
        for index, raw in enumerate(records):
            stats.calls_in += 1
            call, parse_errors = Call.try_parse(raw)
            if call is None:
                stats.parse_errors += 1
                errors.append((index, "; ".join(parse_errors)))
                continue
            verdict = ledger.check(call.call_id, call.fingerprint())
            if verdict == "duplicate":
                stats.duplicates += 1
                continue
            if verdict == "conflict":
                stats.conflicts += 1
                errors.append((index, f"conflicting payload for call_id {call.call_id!r}; first write wins"))
                continue
            if work.full():
                stats.queue_waits += 1
            work.put((index, call))
            if failure:
                break
    finally:
        for _ in threads:
            work.put(None)
        for thread in threads:
            thread.join()
        stats.wall_s = clock() - started_wall

    if failure:
        raise RuntimeError("audit worker failed") from failure[0]

    results.sort(key=lambda pair: pair[0])
    return StreamResult(
        reports=[report for _, report in results],
        stats=stats,
        errors=errors,
        reviews=reviews,
    )
