# Interview preparation — Problem 4

Structure: component cards (the 12 questions a panel will ask about each
component), then the question bank A–H, then modified-constraint drills, then a
one-page cheat sheet. Everything here maps to code you can open and point at.

---

## Card 1 — Three-valued temporal monitors

1. **In one sentence:** each compliance rule is a small exact automaton over a
   sequence of detected events that answers "violated", "satisfied", or "I
   cannot tell".
2. **Why here:** detectors are imperfect; a two-valued monitor would turn
   detection uncertainty into an unjustified "clean".
3. **Where it helped concretely:** `violated` dominates, so a provable breach is
   never diluted by an unrelated ambiguity; and uncertainty is attributed to the
   two rules that read the event, not to the whole call.
4. **Advantages:** O(turns) per rule; no model in the decision path; each pattern
   has a brute-force oracle, so correctness is testable rather than asserted.
5. **Limits:** only five patterns; no metric/time constraints (`within 30s`), no
   nesting, no negation of composite formulas.
6. **Alternatives:** LTL/MTL library (heavy, hard to defend, overkill);
   regex-over-whole-transcript (cannot express ordering); LLM judging the rule
   (nondeterministic, unprovable).
7. **Choose the alternative when:** you need `within 30 s of` (use MTL with real
   timestamps) or rules composed of arbitrary boolean structure.
8. **Failure modes:** event at the same turn as its consequence (strict `<` is
   deliberate and tested); greedy matching under partial information — *this was
   a real bug*, found by the abstention property test.
9. **10× scale:** monitors are ~µs; the bottleneck is elsewhere (see Card 4).
10. **Whiteboard:** `precedence(A,B) ⟺ ∀t ∈ B. ∃f ∈ A. f < t`.
11. **Likely follow-ups:** "Why isn't `first` allowed on the same turn?" — because
    same-turn co-occurrence cannot establish that the customer heard the
    disclosure first; "What if two rules conflict?" — they are evaluated
    independently and `violated` wins, so a conflict can only increase severity.
12. **I did not test:** real-world timestamp skew — order comes from the turn
    index, and monotonicity is only recorded, not enforced.

## Card 2 — Property-based testing against an independent oracle

1. **In one sentence:** a second, deliberately naive implementation of every
   monitor, written from the English rule, that the production monitor must agree
   with on randomly generated event traces.
2. **Why here:** a monitor bug means a silent compliance failure; example tests
   only cover cases I already thought of.
3. **Where it helped:** found the greedy `chain_precedence` unsoundness on a
   random seed *after* the targeted tests passed.
4. **Advantages:** exhaustive-ish coverage of small traces; shrinking gives
   minimal counterexamples; the abstention property gives a *soundness* proof
   shape, not just examples.
5. **Limits:** small traces (≤7 turns, ≤4 events) — exponential oracle; no
   timing; property tests are only as good as the properties.
6. **Alternatives:** example-based only (weaker); model checking with a solver
   (more power than a 5-pattern DSL needs); differential testing against a
   reference library (none exists for this DSL).
7. **Choose the alternative when:** the rule language grows past what a naive
   oracle can enumerate — then a solver or a reference implementation.
8. **Failure modes:** an oracle that is wrong in the same way — mitigated by
   writing it from the description, never by refactoring production into it. If
   a test fails, assume production is wrong first.
9. **10× scale:** no runtime cost; CI time is the cost (property tests dominate
   the ~40 s suite).
10. **Whiteboard:** `∀ trace: monitor(trace) = oracle(trace)` and
    `status(known, unknown) ∈ {status(known, ∅), undetermined}`.
11. **Follow-ups:** "What's the difference between the two properties?" —
    equivalence (no ambiguity) and abstention soundness (removing information
    cannot increase certainty).
12. **Not tested:** concurrency *inside* a call (there is none by design — one
    call, one worker).

## Card 3 — Tiered detection (rules → calibrated model → review)

1. **One sentence:** cheap deterministic matching first, a calibrated linear
   model only for the turns rules cannot decide, and a human for the abstention
   band.
2. **Why here:** 100k calls/day means every tier-1 invocation has a real cost,
   and most turns are decidable by structure (Luhn, exact phrases).
3. **Where it helped:** in-wording false-alarm rate drops 70.65% → 0.00% when
   tier 1 is enabled; tier 0 alone is unusable.
4. **Advantages:** cost is concentrated where information is; tier 2 is sized
   before you pay for it (the band is an explicit number); each tier is
   independently testable.
5. **Limits:** three hops add latency tail (p99 1.38 ms — fine here); tier 1 is
   lexical, so a true paraphrase still fails; tier 2 is a human cost centre.
6. **Alternatives:** LLM judge on every call (cost/nondeterminism/offline);
   model-only (no determinism claim possible); rules-only (70% false alarms,
   measured).
7. **Choose differently when:** you have a cheap, accurate semantic encoder —
   then collapse to two tiers.
8. **Failure modes:** a mis-tuned band floods review (measured: 8.7 items/call at
   the OOD gate); a saturated model is confidently wrong out-of-distribution
   (Card 5 addresses it).
9. **10× scale:** tier-1 scoring becomes the CPU bottleneck first.
10. **Whiteboard:** `cost ≈ 1·p(tier0 decides) + c₁·p(tier1 needed) + c₂·p(review)`.
11. **Follow-ups:** "How do you know 1% FPR is right?" — it is a business
    number I expose, not one I discovered; the coverage–risk curve lets you pick
    a different point without retraining.
12. **Not tested:** adversarial callers who deliberately stay in the review band
    to exhaust reviewers.

## Card 4 — Threads, bounded queue, idempotency ledger

1. **One sentence:** one ordered producer for dedupe plus stateless worker
   threads pulling from a bounded queue.
2. **Why here:** at-least-once transports redeliver; a double-counted breach is
   a wrong report, and unbounded queues are how audits OOM during backfills.
3. **Where it helped:** exactly-once test asserts 10 duplicates → 10 audits, and
   conflicting payloads are rejected rather than merged.
4. **Advantages:** dedupe decisions are a function of input order (deterministic);
   worker count provably cannot change a verdict (tested 1/2/4/8); memory is
   O(workers + queue).
5. **Limits:** **GIL** — 8 workers are *slower* than 1 (603 vs 1076 calls/s);
   the ledger is per-process, so replicas need a shared store.
6. **Alternatives:** `multiprocessing` (real parallelism, pickling cost, loses
   ordered dedupe); `asyncio` (good for the sink, useless for a CPU-bound loop);
   single-threaded (no backpressure isolation).
7. **Choose differently when:** sustained load > ~900 calls/s/pod → process
   replicas + partitioned queue + Redis ledger with TTL.
8. **Failure modes:** a worker exception must not deadlock the producer — all
   workers signal `task_done` in a `finally`, failure is re-raised after join; a
   ledger eviction under memory pressure weakens exactly-once (bounded on
   purpose, counted in `evictions`).
9. **10× scale:** first the GIL, then review capacity, then ledger memory
   (~80 B/call → 8 MB at 100k, 80 MB at 1M before sharding).
10. **Whiteboard:** dedupe at the ordered edge, parallelise only the pure part.
11. **Follow-ups:** "Why not exactly-once delivery?" — exactly-once *delivery* is
    impossible over an unreliable transport; exactly-once *effect* is achievable
    with an idempotency key, which is what this is.
12. **Not tested:** multi-process ledger contention (single process by design).

## Card 5 — Familiarity gate (OOD refusal)

1. **One sentence:** if too many of a turn's words were never seen in training,
   the model may neither assert nor clear an event there.
2. **Why here:** measured 6.9% false-clean and 52% false-alarm on unseen wording
   *with zero deferral* — the model was confidently wrong.
3. **Where it helped:** shifted track false-clean 6.90% → 0.43%, false-alarm
   52.4% → 0.6%, at 54% deferral.
4. **Advantages:** one auditable number (in-vocabulary ratio); threshold chosen
   on in-distribution data only; behaviour is "stop vouching", the correct
   default for compliance.
5. **Limits:** crude signal — familiar words in an unfamiliar pattern pass;
   deferral cost is large; adds a knob that can be abused to hide failures.
6. **Alternatives:** trust the probability (measured failure); entropy/margin
   (saturated under shift, so unusable); embedding-space distance (needs the
   dependency we excluded).
7. **Choose differently when:** an embedding tier exists — then use embedding
   distance as the familiarity signal and keep this as a fallback.
8. **Failure modes:** too-strict gate → review flood (8.7 items/call); too-loose
   → back to silent false-cleans. The sweep table in `out/eval.json.ood_gate`
   makes the trade explicit.
9. **10× scale:** review capacity, immediately.
10. **Whiteboard:** `defer if (#tokens ∉ V_train)/#tokens < τ`, τ chosen as
    max τ with in-distribution deferral ≤ 5%.
11. **Follow-ups:** "Isn't that just an OOD detector?" — yes, a weak and
    therefore honest one; it is a *veto*, not a classifier.
12. **Not tested:** code-switched calls, domain-shift within familiar vocabulary.

## Card 6 — Calibration and threshold selection

1. **One sentence:** per-event isotonic calibration fitted on out-of-fold scores,
   with the operating point chosen from the ROC at a stated false-positive
   budget.
2. **Why here:** a probability that is not calibrated cannot be thresholded
   meaningfully, and per-event base rates differ by orders of magnitude.
3. **Where it helped:** in-wording Brier 0.000–0.036 and ECE 0.000–0.036 for the
   lexical events; out-of-wording for the disclosure event Brier 0.21 — the
   honest signal that marked it as unreliable.
4. **Advantages:** the FP budget is a business number; OOF avoids threshold
   overfitting; per-event models avoid optimising an average nobody owns.
5. **Limits:** isotonic is fitted in the OOF score space but applied to the
   refit model (mild mismatch, stated); isotonic needs ≥40 positives, else raw
   scores; with ~50 positives the CI on recall is wide.
6. **Alternatives:** 0.5 threshold (arbitrary); F1-optimal (imports class
   balance into a compliance decision); Platt scaling (smoother, less flexible).
7. **Choose differently when:** positives < ~20 → use Platt/beta calibration.
8. **Failure modes:** a saturated model (all scores 0/1) makes the abstention
   band collapse — we enforce a minimum 0.05 band width so review is exercised.
9. **10× scale:** calibration itself is offline; no runtime cost.
10. **Whiteboard:** ECE = Σ (n_b/N)|acc_b − conf_b|; Brier = mean (p − y)².
11. **Follow-ups:** "Why is precision 1.0 suspicious?" — because the corpus is
    separable in-wording; that is exactly why the out-of-wording track exists.
12. **Not tested:** calibration drift over time (no temporal data).

## Card 7 — Synthetic corpus with construction-time ground truth

1. **One sentence:** a seeded generator that writes the calls *and* records which
   events it emitted, so the label is a fact about construction rather than an
   annotation.
2. **Why here:** real recordings are unpublishable, and hand labelling would be
   us labelling our own test.
3. **Where it helped:** made distribution shift measurable as two tracks
   (in-wording ceiling vs out-of-wording stress); caught the unconditional-chain
   policy bug in minutes (135 mislabels).
4. **Advantages:** reproducible (same seed → identical digest); gold rule status
   comes from the oracle-tested monitors; disjoint wording families make "unseen"
   literal.
5. **Limits:** synthetic — no overlap, interruption, accent or true ASR; noise is
   lexical only, so digit misrecognition is unmeasured; 16 scenarios is not a
   traffic distribution.
6. **Alternatives:** hand-labelled set (irreproducible); LLM-generated
   transcripts (nondeterministic, and the generator becomes the thing under
   test); public datasets (no policy labels, licence risk).
7. **Choose differently when:** ≥500 real labelled calls exist — keep this as the
   regression suite and add a real track; do not delete it.
8. **Failure modes:** a generator that drifts toward the lexicon (guarded by
   `test_out_of_wording_track_is_not_solvable_by_lexicon_alone`); noise changing
   the label (guarded by `_pii_free` and by never mutating digits).
9. **10× scale:** generation is the evaluation cost, not the runtime cost.
10. **Whiteboard:** gold = f(script), predicted = f(pipeline(transcript)).
11. **Follow-ups:** "Isn't evaluating on your own generator circular?" — the
    labels come from the script, the detector never sees the script, and the test
    wording families are disjoint from both the policy and the training split.
12. **Not tested:** real telephony ASR.

## Card 8 — Structural PII detection and redaction

1. **One sentence:** card numbers are found by shape plus Luhn checksum, spoken
   digits are reconstructed from word runs, and everything is redacted before it
   can reach a reviewer.
2. **Why here:** "never speak a full PAN" is a data property, not a phrasing; and
   a review queue that carries live PANs recreates the exposure.
3. **Where it helped:** `R05`/`R06` hold 100% recall with 0% deferral even in the
   shifted track, because they do not depend on wording.
4. **Advantages:** checksum gives a measurable FP rate; no model, no download;
   redaction is idempotent and tested.
5. **Limits:** email/phone regexes are loose (phone requires separators or ≤11
   digits to avoid matching account numbers); no IBAN/mod-97; spoken digits are
   only reassembled for PAN, not for SSNs.
6. **Alternatives:** NER model (dependency, unverifiable); digit suppression
   (breaks legitimate balance utterances); allow-list (defeated by a single
   unlisted format).
7. **Choose differently when:** IBANs or account numbers become in-scope — add
   mod-97 as another structural check.
8. **Failure modes:** digit-word corruption by ASR (unmeasured, flagged); a
   filler inserted mid-number (solved by disfluency stripping, and that fix
   introduced two of the ten logged incidents).
9. **10× scale:** regex cost is linear and small; redaction runs only on reviews.
10. **Whiteboard:** Luhn: double every second digit from the right, sum digits,
    total ≡ 0 (mod 10).
11. **Follow-ups:** "Why does 10% of random 16-digit runs pass?" — that is the
    checksum's design; it is a filter, not a proof, and the policy treats a
    passing run as a violation on purpose (false positive beats false negative).
12. **Not tested:** non-card account identifiers.

## Card 9 — Determinism and canonical serialisation

1. **One sentence:** same input ⇒ byte-identical output, enforced by tests
   including a different `PYTHONHASHSEED`.
2. **Why here:** an audit report that changes between runs cannot be used as
   evidence, and a diff-based review of two runs is impossible.
3. **Where it helped:** forced wall-clock latency out of `CallReport` into a
   separate metrics channel — otherwise every run would differ.
4. **Advantages:** reproducible diffs; safe caching; subprocess test proves the
   property is real, not incidental.
5. **Limits:** sorted keys + fixed separators cost a little serialisation speed;
   timestamps must be injected, never read inside the audit path.
6. **Alternatives:** timestamped reports (nicer for ops, worse for evidence);
   hash-of-input caching (adds state).
7. **Choose differently when:** you need an audit trail of *when* each verdict
   was produced — add a wrapper record, not a field in the verdict.
8. **Failure modes:** iterating a `set` of strings, `dict` insertion order from
   `json.loads`, float formatting — all three are covered by the determinism
   test.
9. **10× scale:** irrelevant at this size.
10. **Whiteboard:** canonical JSON = sorted keys, no spaces, `allow_nan=False`,
    trailing newline.
11. **Follow-ups:** "Why not just hash the report?" — we do (`Call.fingerprint`),
    for dedupe; it is a different concern from equality of the audit output.
12. **Not tested:** cross-platform float differences (all arithmetic is
    well-conditioned and numpy is pinned).

---

## Question bank (A–H)

**A. Why X over Y?** Every "why" answer is in `docs/DECISIONS.md` as a card with
options, rejection reasons and flip conditions. The pattern to say out loud:
*"I chose X because of constraint C, measured it with E, and I would switch to Y
if F happened."*

**B. Correctness & invariants (35%).** List I1–I7 from `submission §5`, name the
file and test for each. Emphasise: (i) `clean` is a proof, not a default;
(ii) monitors are oracle-tested; (iii) the abstention property is the one that
found a real bug. Where could floats bite? Only in scores/thresholds, never in
money or counts; all counting is integer, all JSON is canonical. What did you not
test? Real ASR, real telephony, timestamp skew, multi-process ledger.

**C. Software engineering (25%).** Module boundary = *detection* vs *obligation*
vs *verdict*; coupling is highest between `detect/engine.py` and
`policy/schema.py` (both speak event ids). Adding a convention = one YAML rule +
one oracle case. Reproducibility walk-through: base image tag → full lock →
`PYTHONPATH=src` (no install) → model baked at build. If the base tag moved, the
lock still pins wheels; the residual risk is the interpreter patch.

**D. Performance (20%).** Measure with `make bench` (300 sequential latencies +
4 worker counts, warm process). Report p50/p99, not means. Speedup *source*:
algorithmic (tier 0 gate before the DP; one sparse matmul instead of 27 model
calls; candidate gate = multiplicity bound instead of full Levenshtein). Are the
metrics statistically meaningful? Recall/precision carry Wilson CIs; the
disclosure event's Brier 0.21 out-of-wording is the honest "this is not working"
signal. In-sample? No — test wording families never appear in training.

**E. 10× drill.** Bottleneck order: (1) tier-1 matmul CPU, (2) review capacity,
(3) ledger memory, (4) queue lag. Remediation: process replicas behind a
partitioned queue, batch inference across calls, Redis ledger with TTL, autoscale
review by severity tier. Cost to guarantees: sharded ledger weakens exactly-once
across shards unless the partition key is `call_id` (it is).

**F. Modified constraints.** See the drill table below.

**G. AI assistance.** Three incidents from `docs/AI_AUDIT.md` with
symptom → diagnosis → root cause → fix → regression test. Also name what was
rejected (LLM-judge-per-call, committed model, `pytest-timeout` masking a
deadlock).

**H. Behavioural.** Biggest mistake: shipping the first policy DSL with an
unconditional `chain` pattern — it looked reasonable, mislabelled a third of the
corpus, and would have produced a system that flags every compliant call. What I
would do with two more weeks: an embedding tier behind the same interface, a
real-data track, and process-based execution to break the GIL ceiling. Weakest
part shipped deliberately: the synthetic corpus, because without it there is no
honest number at all.

---

## Modified-constraint drills

Legend: **live** = patchable in ≤15 min during a call.

| # | Modified constraint | Affected modules | Minimal change | Tests to add | Risk | Live? |
|---|---|---|---|---|---|---|
| 1 | New policy rule (e.g. no calls after 21:00) | `policies/*.yaml` | new event `scope.meta` + `absence` rule | schema rejection + scenario | scope meta missing in data | ✅ |
| 2 | New pattern (`within 30 s`) | schema + monitors + oracle | 6th pattern + oracle case | property equivalence | timestamp trust | ✅ (small) |
| 3 | FPR budget 1% → 0.1% | tier1 thresholds | retrain with `target_fpr` | calibration test | recall drop, more misses | ✅ |
| 4 | Review capacity halves | `DecisionPolicy.tier0_band`, gate τ | raise τ, re-read sweep | deferral budget test | more silent false-cleans | ✅ |
| 5 | Latency budget 10× tighter | tier0 gate, tier1 matmul | skip tier 1 above queue depth | latency bench | accuracy loss under load | ✅ |
| 6 | Memory capped at 512 MB | `Ledger.max_entries`, queue size | bound both, spill to disk | ledger eviction test | weakened exactly-once | ✅ |
| 7 | No network, no GPU (already true) | — | state it | offline test | none | ✅ |
| 8 | Malformed/duplicated/out-of-order input | ingestion + ledger | already covered | existing invariant tests | none new | ✅ |
| 9 | New language (Hindi/English code-switch) | tier0 lexicons + tier1 vectoriser | add families, retrain; ASR conf semantics | generator families | familiarity gate misfires | ❌ (needs data) |
| 10 | Adversary spams the review band | fusion thresholds | cap reviews/call, severity ordering | adversarial test | reviewer DoS | ✅ |
| 11 | Requirement flips: recall > precision | thresholds | lower `hi` to budget 5% | eval rerun | more false alarms | ✅ |
| 12 | Single-call SLA 5 ms p99 | detect path | precompile, cache tuples | bench assertion | tail risk | partial |
| 13 | Teammate proposes LLM-judge-only | architecture | argue: cost 100k/day, nondeterminism, offline | — | losing determinism | ❌ (concede only with budget) |
| 14 | Regime change: all agents re-prompted | tier1 + gate | monitor deferral rate as the alarm | drift test on deferral | silent degradation | ✅ |
| 15 | Audit must be replayable a year later | reports + lock | add schema version + digest | round-trip test | artefact drift | ✅ |

---

## One-page cheat sheet

**30-second pitch.** "I built an audit pipeline for AI voice agents that treats
'clean' as a proof obligation. Detection is tiered — deterministic matchers, a
calibrated linear model, then a human — while the compliance rules are exact
three-valued monitors with a brute-force oracle. On held-out data it is perfect
in-distribution; on deliberately shifted wording it refuses to certify 54% of
calls instead of falsely clearing 7% of breaches."

**Five decisions + the one reason each.**
1. DSL over code — a closed pattern set is oracle-testable.
2. Three-valued monitors — `clean` must be provable, not likely.
3. Structural PII + Luhn — checksums are an independent oracle.
4. One shared TF-IDF space — 27→1 model calls; offline-safe.
5. Familiarity gate — better to defer than to certify a confident lie.

**Five weaknesses, with mitigation.** Lexical generalisation (measured; fix =
embedding tier) · GIL ceiling (processes) · synthetic corpus (real-data track) ·
digit misrecognition unmeasured (adversarial tests, flagged) · per-process ledger
(Redis with `call_id` partitioning).

**Five numbers.** p50 0.86 ms · p99 1.38 ms · 1076 calls/s single worker · 0%
false-clean in-wording, 0.43% on the shifted track with the gate · 153 automated
tests over 9 modules (property, invariant, adversarial, output-integrity).

**Three next steps.** Embedding tier behind `Tier1Model`'s interface · process
replicas + shared ledger · real labelled call set as a third track.

**Files to open fast.** `src/yubi_safety/policy/monitors.py` (rule semantics) ·
`src/yubi_safety/detect/engine.py::detect` (tiering) ·
`src/yubi_safety/eval/harness.py::calibrate_familiarity` (honest threshold) ·
`tests/test_monitors_oracle.py` (proof) · `docs/DECISIONS.md` (trade-offs).
