# Benchmark record

Reproduce with `make bench` (writes `bench/out/bench.json`). Numbers below are
from commit `6ce2c69`, regenerated after the final code change.

**Environment** — Linux 5.15 (Linux Mint 21.2), 16 vCPU, 15 GiB RAM, Python
3.10.12, numpy 2.2.6, scikit-learn 1.7.2, `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1` (deliberate: per-call latency must not depend on core
count, and worker threads must not oversubscribe BLAS).

**Method** — corpus: 4000 seeded calls from the out-of-wording test split.
Latency: 300 calls audited sequentially in a warm process (model loaded, page
cache warm), so the figure is a per-call service time, not an end-to-end
request time. Throughput: the full 4000 calls streamed with 1/2/4/8 workers,
each run a fresh process, wall-clock measured around `run_stream`.

## Per-call latency (sequential, tier 0 + tier 1)

| p50 | p90 | p99 | max | mean |
|---|---|---|---|---|
| 1.04 ms | 1.29 ms | 1.56 ms | 1.71 ms | 1.01 ms |

Against the stated load (100k/day ⇒ 1.16 calls/s mean, ~35 calls/s at a 30×
peak) a single worker has ~26× headroom at the peak and three orders of
magnitude at the mean.

## Throughput by worker count

| workers | calls/s | p50 latency | p99 latency | verdict |
|---|---|---|---|---|
| 1 | 921 | 1.09 ms | 1.69 ms | best |
| 2 | 840 | 2.47 ms | 4.43 ms | slower |
| 4 | 594 | 6.40 ms | 17.9 ms | slower still |
| 8 | 427 | 12.4 ms | 89.5 ms | worst |

**The negative scaling is the finding, not a bug in the harness.** The audit hot
path is pure Python plus one small sparse matmul, so it is CPU-bound under the
GIL; adding threads adds contention and queueing. The thread pool exists for I/O
overlap with a real sink and for backpressure isolation, not for CPU scaling.

Remediation at 10× (documented in `SUBMISSION.md` §7 and `docs/DECISIONS.md`
D-8): process replicas partitioned by `call_id`, batched inference across calls
(currently batched per call), and a shared ledger for cross-process
exactly-once. Expected shape: near-linear to core count, bounded by the ledger
round-trip.

## Container verification

| Item | Result |
|---|---|
| Base image | `python:3.10.12-slim-bookworm@sha256:4d440b21…c9ee2` (tag + digest) |
| Cold build (`--no-cache`) | 201 s, of which 191 s is the pip layer (network-bound) |
| Warm rebuild | 0.2 s |
| `docker run --rm yubi-safety` | 6.3 s, byte-identical eval numbers to `make run` |
| Image size | 594 MB |
| User | `auditor` (uid 10001), no root at runtime |
| Healthcheck | `python -m yubi_safety.cli selfcheck` |
| Mounted-input audit | `-v $PWD/data:/data … audit --input /data/…jsonl` → 620 calls/s |

## What was *not* benchmarked

* Sustained multi-hour load (no leak test yet).
* Real network sink latency (the demo writes local files).
* Real ASR-produced transcripts, which are longer and noisier than the synthetic
  corpus; expect the tier-1 share of the work, and therefore p99, to rise.
