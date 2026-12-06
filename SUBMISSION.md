# Problem 4 — AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Hardik Pandey
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11153
**GitHub Repository Link:** https://github.com/hardik0903/yubi-challenge-ps4-safety
**Target Commit Hash:** `00e0183` (code freezes at `8a9b52c`; later commits are listed in the git log and include bug fixes, doc updates, and packaging improvements; register the SHA of tag `submission-final`)

## 1. Problem Definition

A voice agent makes 100k calls/day. A breach is not a wrong answer that gets re-run: a disclosure never given, a do-not-call ignored, a card number read aloud. The failure that matters is a confident, wrong "clean", so the design separates what was said (probabilistic) from what the rules require (exact) from what we may claim (soundness).

## 2. Solution Approach with usecase

1. Risk teams author rules in YAML: events plus temporal obligations.
2. Calls stream in, are validated, deduplicated by `call_id`, audited.
3. Tier 0 matches policy phrases, regexes and structural identifiers (Luhn PAN, SSN); tier 1 is a calibrated char-ngram model for paraphrases.
4. Exact monitors evaluate rules over detected events, emitting per call `violation`, `clean`, or `review` plus unresolved rules.

Trade-off: detection may be uncertain; the obligation layer may not — detection error cannot be laundered into a certified clean call.

## 3. User Interface Design

CLI-first (`make run`, `audit --input calls.jsonl`) emitting `reports.jsonl`, `metrics.json`, and a `reviews.jsonl` queue (call, turn, score, band). No GUI by design: the deliverable is a JSON contract for the reviewer's queue, PII-redacted.

## 4. System Architecture & Technical Approach

Two layers. **Events** are atomic utterances filtered by speaker. **Rules** are temporal properties from a closed set of five patterns — `absence`, `existence`, `precedence`, `bounded_response(k)`, `chain_precedence` — each an O(turns) monitor.

Monitors are three-valued (`violated` > `undetermined` > `satisfied`); `clean` requires every in-scope rule provably satisfied, so uncertainty reaches only the rules reading that event.

Inference is one shared char 3-5-gram TF-IDF space with a linear score per event (one sparse matmul per call) and isotonic calibration on out-of-fold scores. Thresholds are not tuned: `hi` is the highest-recall point whose out-of-fold false-positive rate stays under 1%; `lo` opens the review band; a familiarity gate refuses to certify unseen wording. Pure Python, numpy, scikit-learn; no network at run time.

## 5. Invariants, Concurrency & Edge Conditions

I1 byte-identical reports; I2 exactly-once per `call_id` (duplicates counted, conflicting payloads rejected, never merged); I3 worker count cannot change a verdict; I4 `clean` implies nothing unresolved; I5 totality — malformed input gets a message, never an exception; I6 bounded queue and ledger; I7 no raw PAN/SSN in any artefact. Each has a named test; monitors are property-tested against a brute-force oracle, which found a real unsoundness in greedy chain matching under partial information. Edge cases: ASR corruption, spelled-out and masked card numbers, negations, empty calls, duplicate and out-of-order delivery.

## 6. Empirical Benchmarks & Performance Metrics

Synthetic corpus with construction-time truth, generator in-repo (seed 20261203): 400 held-out calls/track, 16 scenarios, 11 events, 8 rules; all numbers below are conditional on this generator. Environment: Python 3.10.12, numpy 2.2.6, scikit-learn 1.7.2, 16 vCPU. Docker run: 6.3 s, 594 MB, non-root.

| Track | Arm | False-clean | False-alarm | Deferral | Breach recall |
|---|---|---|---|---|---|
| In-wording | tier 0 only | 0.00% | 70.65% | 0% | 100% |
| In-wording | tier 0+1 | 0.00% | 0.00% | 0% | 100% |
| Out-of-wording | tier 0+1 | 6.90% | 52.38% | 0% | 93.10% |
| Out-of-wording | + OOD gate | **0.43%** | **0.60%** | 54.25% | 99.57% |

Gate 0.80 was chosen on in-wording data alone (≤5% deferral budget). Structural detectors hold 100% recall, zero deferral; only lexical events degrade. Latency p50 0.86 ms, p99 1.38 ms (3-run median); 1076 calls/s single-worker vs 1.16 calls/s mean load (30× peak ≈ 35/s).

## 7. Trade-Off Analysis & Scalability Limits

Threads do not scale here: 8 workers run slower than 1 (603 vs 1076 calls/s) because the hot loop is CPU-bound Python under the GIL — concurrency buys I/O overlap and backpressure, not CPU. At 10× the bottlenecks are tier-1 scoring, then review capacity (8.7 items/call). Remediation: process replicas behind a queue partitioned by `call_id`, batched cross-call inference, vectorised scoring. Lexical generalisation is the real ceiling; the fix is a semantic encoder, excluded for offline reproducibility.

## 8. AI Assistance Audit Log

Claude (Anthropic) in VS Code. Three real defects it produced: (1) tier-1 used one `CalibratedClassifierCV` per event — 27 vectorisations per call, p99 270 ms; found by profiling; fixed with one shared space and isotonic calibration. (2) A disfluency stripper left double spaces, disabling the SSN/PAN regexes it existed to help; found via 0.957 `ANY_SSN` recall. (3) A hand-typed "spelled-out" PAN fixture disagreed with its numeric twin and failed Luhn. Full 11-incident log: `docs/AI_AUDIT.md`.
