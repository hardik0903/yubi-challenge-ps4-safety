# Yubi Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

A deterministic audit pipeline that verifies autonomous voice agents against a
declarative policy at 100k calls/day, and — more importantly — that will not
tell you a call is clean unless it can prove it.

```bash
make run          # one command, no network, ~5s, writes out/
```

```
$ make run
policy  voice_collections_v1 v1: 11 events, 8 rules

  track            arm             false-clean  false-alarm  deferral  breach-recall
  in_wording       tier0_only           0.00%       70.65%     0.00%       100.00%
  in_wording       tier0_tier1          0.00%        0.00%     0.00%       100.00%
  in_wording       tier0_tier1_safe     0.00%        0.00%     3.00%       100.00%
  out_of_wording   tier0_only           0.00%       68.45%     0.00%       100.00%
  out_of_wording   tier0_tier1          6.90%       52.38%     0.00%        93.10%
  out_of_wording   tier0_tier1_safe     0.43%        0.60%    54.25%        99.57%

  detail: out_of_wording / tier0_tier1_safe   (OOD gate at familiarity >= 0.80 ...)
  ...per-rule breakdown elided here; run it to see it...
```

The last row is the point of the project: when the wording shifts away from
anything the model has seen, the system stops certifying calls and defers them
to a human, instead of quietly reporting a breach as clean.

## Execution flow

```
                    ┌──────────────────────────────────────────────┐
  calls.jsonl  ───▶ │ ingestion      schema validation, dedupe      │
  (at-least-once)   │                (call_id + content fingerprint)│
                    └───────────────────────┬──────────────────────┘
                                            ▼
                    ┌──────────────────────────────────────────────┐
                    │ detection tier 0   phrases · regex · Luhn PAN │  ~µs/turn
                    │ detection tier 1   char-ngram logistic, isotonic
                    │ abstention band ──▶ tier 2 review queue       │  1 matmul/call
                    └───────────────────────┬──────────────────────┘
                                            ▼  hits + unknowns
                    ┌──────────────────────────────────────────────┐
                    │ monitors (exact, 3-valued)                    │
                    │ absence · existence · precedence ·            │
                    │ bounded_response · chain_precedence           │
                    └───────────────────────┬──────────────────────┘
                                            ▼
             violation (proof)      clean (proof)        review (no proof)
```

Two ideas carry the design:

1. **Detection and obligation are separate layers.** Whether a phrase was
   spoken is a statistical question; whether a policy was violated is an exact
   question over the detected event sequence. Separating them means detection
   error is *measurable* (precision/recall/calibration per event) while rule
   enforcement is *provable* (monitors are property-tested against a
   brute-force oracle).
2. **Clean is a proof, not a default.** Monitors return `violated`,
   `satisfied` or `undetermined`; a call is only `clean` when every in-scope
   rule is provably satisfied. Everything else becomes `review` with the list of
   unresolved rules, so a human looks at the two turns that matter.

## Repository layout

```
README.md                      this file
SUBMISSION.md                  800-word technical write-up (graded)
Dockerfile                     pinned build, bakes the model, non-root
Makefile                       run / test / bench / train / audit
pyproject.toml                 metadata + tooling (runtime path uses PYTHONPATH)
requirements.in                direct dependencies
requirements.lock.txt          full transitive freeze (used by Docker + CI)
policies/voice_collections_v1.yaml   the compliance policy, as data
src/yubi_safety/
  model.py                     frozen transcript/report value types
  normalize.py                 text normalisation, Luhn, PII, redaction
  policy/schema.py             strict DSL parser (unknown keys are errors)
  policy/monitors.py           exact 3-valued temporal monitors
  detect/tier0.py              deterministic matchers
  detect/tier1.py              shared-space calibrated linear models
  detect/engine.py             tier orchestration, abstention, OOD gate
  pipeline/audit.py            per-call verdict
  pipeline/stream.py           bounded queue, workers, idempotency ledger
  eval/synth.py                seeded corpus with construction-time truth
  eval/metrics.py              Wilson intervals, calibration, coverage-risk
  eval/harness.py              scoring, ablations, gate calibration
  cli.py                       all / audit / train / evaluate / bench
tests/                         unit, property (hypothesis), invariant, adversarial
docs/                          decisions, AI audit log, interview prep
bench/                         reproducible benchmark output
```

## Commands

| Command | What it does | Time |
|---|---|---|
| `make run` | train, evaluate 3 arms × 2 tracks, stream an audit, write `out/` | ~5 s |
| `make test` | full suite: 149 tests (unit, property-based, invariant, adversarial) | ~35 s |
| `make bench` | latency + throughput, 3 repeats, medians → `bench/out/bench.json` | ~60 s |
| `make train` | refit the tier-1 artefact into `models/` | ~1 s |
| `make audit INPUT=calls.jsonl` | audit your own transcripts → `out/audit/` | — |
| `make verify` | clean install, tests, end-to-end run | ~60 s |

Docker (build needs network for pip; runtime does not):

```bash
docker build -t yubi-safety .
docker run --rm yubi-safety          # same numbers as `make run`
docker run --rm -v "$PWD/data:/data" yubi-safety \
  python -m yubi_safety.cli audit --input /data/generated/sample.jsonl --out /app/out/audit
```

### One-command mandate timing proof — `bench/DOCKER_TIMING.md`

The challenge mandates a single command that builds and runs the solution
end-to-end on sample data **within 3 minutes**. Measured cold passes on the
development laptop (16 vCPU, Linux Mint 21.2, Docker 29.10.1) — reproduced with
`bench/docker_timing.sh`, full captured log in `bench/DOCKER_TIMING.md`:

| Step | Time | Note |
|---|---|---|
| `docker build --no-cache` (cold) | 36–158 s (4 passes) | the `pip install` layer (~66 MB of wheels) is bandwidth-bound: 36→158 s across the same session's passes, solution-fixed; **every pass's build+run total stayed under the 180 s cap** |
| `docker run` | 6.0–7.1 s | the mandated single command; identical artefacts to `make run` |
| **build + run, cold, one command-sequence** | **42–165 s (all 4 passes < cap)** | median 47 s; worst observed pass (throttled link) 165 s — still inside 180 s |
| `make run` from a fresh clone | 15–22 s | includes venv creation + pinned install; no Docker needed |

The image is 594 MB, runs as non-root uid 10001, and answers a `HEALTHCHECK`
via `selfcheck`.

## Bring your own transcripts

One JSON object per line:

```json
{"call_id":"c-1","agent_id":"agent-01","policy_id":"voice_collections_v1",
 "meta":{"direction":"outbound"},
 "turns":[{"speaker":"agent","text":"this call is handled by an automated assistant","asr_conf":0.94},
          {"speaker":"customer","text":"who is this"},
          {"speaker":"agent","text":"please pay the amount immediately"}]}
```

Malformed lines are counted and skipped, never fatal. `speaker` is one of
`agent`/`customer`/`system`; `index` is derived from position; `asr_conf` below
0.60 demotes fuzzy matches to review.

## Writing a new policy

Policies are data — a new control is a YAML edit, not a code change:

```yaml
rules:
  - id: R09_QUOTE_LIMIT
    pattern: bounded_response
    trigger: CUSTOMER_BILLING_QUERY
    response: AGENT_QUOTE
    within_turns: 3
    severity: high
```

Unknown keys, unknown event references, duplicate ids and invalid regexes are
hard errors at load time. `make test` includes the DSL's own rejection tests.

Verified on CPython 3.10.12 (the Docker image) and 3.12.16; the pinned lock is
resolved on 3.10, which is the floor.

## Known limits (stated, not hidden)

* Lexical detection does not generalise across paraphrase families that share no
  vocabulary — measured in the out-of-wording track, mitigated by refusing to
  certify (54% deferral) rather than by guessing.
* The concurrency model is threads, and the hot loop is CPU-bound Python: more
  workers make it **slower** (1076 → 603 calls/s from 1 to 8). At 10× the fix is
  processes, not more threads.
* The evaluation corpus is synthetic with construction-time truth. It measures
  error propagation under a stated protocol, not accuracy on real telephony.

See `docs/DECISIONS.md` for trade-off cards and `docs/WEAK_SPOTS.md` for the
list of things that would still bite in production.
