# Yubi Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

A deterministic audit pipeline for autonomous voice agents. It reads call transcripts and decides — with proof — whether a call is **clean**, a **violation**, or should go to **human review**.

> **Core rule:** *"clean" is a proof, not a default.* A call is only certified clean when every policy rule is provably satisfied.

## Quick start

One command, no Docker needed:

```bash
make run
```

With Docker (single line):

```bash
docker build -t yubi-safety . && docker run --rm yubi-safety
```

Both build and run end-to-end on the bundled sample corpus. `make run` finishes in ~15–22 s from a fresh clone; the Docker run phase is ~6–7 s (cold build ~38 s — the pip layer is network-bound; on a throttled ~0.4 MB/s link it can take ~3 min). See [`bench/DOCKER_TIMING.md`](bench/DOCKER_TIMING.md) for a measured, reproducible timing proof.

## What it does

The pipeline separates two concerns:

1. **Detection** — *what was said?*  
   - Tier 0: policy phrases, regexes, Luhn-valid PAN/SSN detection (~µs/turn).
   - Tier 1: calibrated char-ngram model for paraphrases (one sparse matmul/call).
   - An **OOD gate** refuses to certify wording the model has never seen.

2. **Obligation** — *did the policy hold?*  
   Exact temporal monitors over detected events: `absence`, `existence`, `precedence`, `bounded_response(k)`, `chain_precedence`. Each returns `violated`, `satisfied`, or `undetermined`.

If a rule is `undetermined`, the call becomes `review` — never `clean`.

```
                    ┌──────────────────────────────┐
  calls.jsonl ────▶ │ ingestion  · schema · dedupe  │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │ tier 0  phrases · regex · PAN │
                    │ tier 1  char-ngram + isotonic │
                    │ OOD gate  refuses certifying  │
                    └──────────────┬───────────────┘
                                   ▼  hits + unknowns
                    ┌──────────────────────────────┐
                    │ monitors  exact, 3-valued     │
                    │ absence · existence ·         │
                    │ precedence · bounded_response │
                    │ chain_precedence              │
                    └──────────────┬───────────────┘
                                   ▼
          violation (proof)   clean (proof)   review (no proof)
```

## Results on the bundled benchmark

Run `make run` to regenerate these numbers. They are conditional on the synthetic generator in `src/yubi_safety/eval/synth.py`.

```
  track            arm                  false-clean  false-alarm  deferral  breach-recall
  in_wording       tier0_tier1_safe        0.00%        0.00%      3.00%      100.00%
  out_of_wording   tier0_tier1_safe        0.43%        0.60%     54.25%       99.57%
```

The point: when wording shifts away from anything the model has seen, the system refuses to certify calls instead of quietly reporting breaches as clean.

## Main commands

| Command | What it does | Typical time |
|---|---|---|
| `make run` | Full demo: train, evaluate, stream audit, write `out/` | 15–22 s fresh / 5 s warm |
| `make test` | ~152 tests: unit, property-based, invariant, adversarial | ~12 s |
| `make bench` | Latency + throughput benchmarks → `bench/out/bench.json` | ~60 s |
| `make audit INPUT=calls.jsonl` | Audit your own transcripts → `out/audit/` | — |
| `make verify` | Clean install + tests + end-to-end run | ~60 s |

## Run with your own transcripts

Format: one JSON object per line.

```json
{"call_id":"c-1","agent_id":"agent-01","policy_id":"voice_collections_v1",
 "meta":{"direction":"outbound"},
 "turns":[{"speaker":"agent","text":"this call is handled by an automated assistant"},
          {"speaker":"agent","text":"please pay the amount immediately"}]}
```

Then:

```bash
make audit INPUT=calls.jsonl
```

Malformed lines are counted and skipped, never fatal.

## Change the policy

Rules are data, not code. Add a control by editing `policies/voice_collections_v1.yaml`:

```yaml
rules:
  - id: R09_QUOTE_LIMIT
    pattern: bounded_response
    trigger: CUSTOMER_BILLING_QUERY
    response: AGENT_QUOTE
    within_turns: 3
    severity: high
```

Unknown keys, missing events, duplicate ids, and invalid regexes are hard errors at load time.

## Repository structure

```
README.md                  this file
SUBMISSION.md              800-word technical write-up
Dockerfile                 pinned build, non-root, HEALTHCHECK
Makefile                   run / test / bench / train / audit
requirements.lock.txt      full transitive dependency freeze
policies/                  declarative compliance policies
src/yubi_safety/
  policy/                  schema parser + exact temporal monitors
  detect/                  tier 0 + tier 1 + engine
  pipeline/                auditor + streaming executor with dedupe ledger
  eval/                    synthetic generator + metrics + harness
  cli.py                   all / audit / train / evaluate / bench
tests/                     153 tests covering invariants and adversarial cases
bench/                     benchmark results + Docker timing proof
docs/                      decisions, AI audit log, interview prep
```

## Key invariants

- **Determinism:** `PYTHONHASHSEED` does not change outputs; reports are byte-identical across runs.
- **Exactly-once:** duplicate `call_id`s are deduplicated; conflicting payloads are rejected, never merged.
- **Totality:** malformed input produces a message, never an exception.
- **PII confinement:** raw PANs/SSNs are redacted from reports and review queues.

See `tests/test_invariants.py` for the named test for each invariant.

## Honest limits

- **Out-of-wording lexical events** may be missed; the deployment arm handles this by deferring ~54% of calls rather than guessing.
- **Thread-based concurrency** does not scale CPU throughput under the GIL (8 workers are slower than 1). At 10× load the fix is process replicas, not more threads.
- **The benchmark is synthetic** with construction-time truth. It measures error propagation under a stated protocol, not accuracy on real telephony.

For a deeper self-critique, see `docs/WEAK_SPOTS.md`.

Verified on CPython 3.10.12 (Docker image) and 3.12.16; the pinned lock is
resolved on 3.10, which is the floor. Python 3.10–3.13 is expected to work;
3.14 may not have binary wheels for numpy 2.2.6 and scipy 1.15.3 — use Docker
if your interpreter is newer.
