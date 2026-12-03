# Benchmark record

Reproduce with `make bench` on the submitted tree (~60 s; writes
`bench/out/bench.json`). No machine-specific tuning is applied — the runner
reads its own numbers before quoting them, and so should you.

**Environment** — Linux 5.15 (Linux Mint 21.2), 16 vCPU, 15 GiB RAM, CPython
3.10.12, numpy 2.2.6, scikit-learn 1.7.2, `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1` (deliberate: per-call latency must not depend on core
count, and worker threads must not oversubscribe BLAS).

**Method** — corpus: 4000 seeded calls from the out-of-wording test split.
Latency: 300 calls audited sequentially in a warm process (model loaded, page
cache warm), so the figure is per-call service time, not end-to-end request
time. Throughput: the full 4000 calls streamed with 1/2/4/8 workers, each run a
fresh process. **Every cell is the median of 3 runs**, with min–max and spread.

## Why medians

The first version of this file quoted a single run per cell. Re-running the same
command on the same machine hours later produced **921 → 1076 calls/s (+17%)**
for the identical code, because the machine was idle rather than busy. A single
wall-clock run on a laptop is not evidence, and a difference between two
configurations that is smaller than the between-session drift is not a result.
Within a session, the spread below is 0.6–3.5%; across sessions it is ~17%. The
*shape* of the result (more threads → fewer calls/s) held in every session.

## Per-call latency (sequential, tier 0 + tier 1, ms)

| p50 | p90 | p99 | max | mean |
|---|---|---|---|---|
| 0.86 [0.84–0.87] | 1.12 [1.09–1.13] | 1.38 [1.36–1.43] | 1.92 [1.44–2.90] | 0.84 [0.83–0.86] |

Against the stated load (100k/day ⇒ 1.16 calls/s mean, ~35 calls/s at a 30×
peak) one worker has ~30× headroom at the peak and ~930× at the mean.

## Throughput by worker count

| workers | calls/s (median [min–max]) | spread | p50 (ms) | p99 (ms) |
|---|---|---|---|---|
| 1 | 1076 [1068–1081] | 1.2% | 0.91 | 1.53 |
| 2 | 1008 [1003–1009] | 0.6% | 2.04 | 4.03 |
| 4 | 734 [734–746] | 1.6% | 5.13 | 17.14 |
| 8 | 603 [591–612] | 3.5% | 8.16 | 67.09 |

**The negative scaling is the finding, not a harness bug.** The audit hot path is
pure Python plus one small sparse matmul, so it is CPU-bound under the GIL;
adding threads adds contention and queueing, and p99 degrades by an order of
magnitude while total throughput falls 44%. The thread pool exists for I/O
overlap with a real sink and for backpressure isolation, not for CPU scaling.

Remediation at 10× (see `SUBMISSION.md` §7 and `docs/DECISIONS.md` D-8): process
replicas partitioned by `call_id`, batched inference across calls (currently
batched per call), and a shared ledger for cross-process exactly-once. Expected
shape: near-linear to core count, bounded by the ledger round-trip.

## What was *not* benchmarked

* Sustained multi-hour load (no leak test yet).
* Real network sink latency (the demo writes local files).
* Real ASR transcripts, which are longer and noisier than the synthetic corpus;
  expect the tier-1 share of the work, and therefore p99, to rise.
* NUMA/pinned-core effects; this is a laptop, not a production host.
