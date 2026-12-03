# Decision log

Every card is written so it can become an interview answer verbatim. The
"Evidence" line names the artefact (test, benchmark file, or measured number) a
reviewer can re-run.

---

### D-1: Problem selection — Problem 4 over 1/2/3/5

Context / constraint driving it: 72h to a defensible system; strongest existing
skill is detection/LLM systems, weakest are fixed-income conventions and
low-latency infrastructure (from the brief's own fit analysis).

| Option | Use when | Do NOT use when | Pros | Cons | Cost | Defensibility |
|---|---|---|---|---|---|---|
| P1 bond engine | you can spend 20h+ on conventions | finance is new to you | best oracle (QuantLib parity) | domain ramp dominates | 30h | medium |
| P2 illiquid valuation | ML depth is the portfolio you want | you need ground truth cheaply | provable calibration | credit domain ramp | 25h | high |
| P3 market maker | exchange spec is published | protocol is unknown | highest ceiling (tournament) | unknown spec, microstructure depth | 35h+ | low |
| **P4 voice safety** | background is detection/LLM | reviewers demand quant-finance | provable invariants, offline, deterministic | can read as "rules + classifier" | 20h | **high** |

Chosen: P4. Why: the invariant story is the strongest of the five (known ground
truth, no market simulation, no exchange spec), and the quantitative work
(calibration, coverage–risk, review cost) is real rather than decorative.
Rejected: P3 (unknown protocol — a gamble, not an engineering plan); P1/P2
(domain ramp would consume the time budget the defence needs).
Flip conditions: switch to P2 if the reviewer set is finance-heavy; switch to P3
only if a protocol/fee/tick spec arrives with ≥30h left.
Risks: a safety/MLOps submission may be read as less "systems" than a market
maker. Mitigation: the concurrency, determinism and bounded-memory work is
first-class, not decoration.

---

### D-2: A declarative DSL instead of rules-in-code

Context: compliance rules change weekly and are owned by a risk team; every
change must be reviewable, and a typo must not silently disable a control.

| Option | Use when | Do NOT use when | Pros | Cons |
|---|---|---|---|---|
| Python predicate functions | <10 rules, all engineers | non-engineers edit rules | trivial to start | no validation, no testable pattern set |
| **YAML DSL + strict schema** | rules are data, change often | rules need arbitrary logic | closed pattern set, provable, diff-reviewable | cannot express novel logic without a schema change |
| Full temporal-logic language (e.g. MTL parser) | you need arbitrary nesting | you need it defended in 800 words | maximal expressiveness | parser + semantics you must defend line by line |

Chosen: strict YAML DSL with five patterns. Unknown keys, unknown event refs,
duplicate ids and invalid regexes are hard errors.
Why: a closed pattern set is what makes an independent brute-force oracle
possible; open-ended predicates are not oracle-testable.
Rejected: embedded Python (untestable as a *class*); a general temporal-logic
parser (unnecessary power, unbounded defence surface).
Flip conditions: if a rule needs two quantifiers or a metric constraint (`within
30s of`), add one pattern plus one oracle case — that is a 1-class change.
Evidence: `tests/test_policy_schema.py` (16 rejection tests), `policies/*.yaml`.

---

### D-3: Three-valued monitors (`violated` / `undetermined` / `satisfied`)

Context: detectors are wrong in both directions. Reporting `clean` on an
unresolved event is the one error class that destroys the product's purpose.

Alternatives considered: two-valued monitors with a tuned threshold (simple, but
"clean" then means "probably"); LLM adjudication of every call (unbounded cost,
nondeterministic, offline-unsafe); dropping uncertain calls entirely (loses
`violation` proofs that are already sound).

Chosen: Kleene-style three-valued evaluation with `violated` dominating, and
uncertainty propagated *only* to rules that read the event.
Why: soundness becomes structural rather than a tuning exercise — a test asserts
`clean ⇒ undetermined_rules == ()`.
Rejected: threshold-only (no soundness guarantee); LLM-per-call (cost/latency at
100k/day; cannot be the only path offline).
Flip conditions: if review capacity is the binding constraint, widen `lo`
(more assertions, more risk) — a policy decision, made in data, not code.
Evidence: `tests/test_monitors_oracle.py` (equivalence + abstention soundness),
`test_invariant_i4_*`.

---

### D-4: Structural PII detection (Luhn) instead of phrase/NER matching

Context: "never speak a full card number" cannot be enforced by wording — the
number is data, not language.

Options: regex digits only (≈100% false positives on any long digit run); regex +
Luhn (≈10% of random runs pass by construction, near-zero on real digits);
NER model (new dependency, offline weight, unverifiable behaviour); deny-all
digits (unusable — balances contain digits).

Chosen: regex-shaped candidates + Luhn checksum, plus spoken-digit-run
reconstruction so "four one one one…" is caught.
Why: the checksum is an *independent oracle* — it gives a measurable false
positive rate instead of a rhetorical one, and it is explainable in one sentence.
Rejected: NER (dependency + unverifiable); digit suppression (kills legitimate
utterances).
Flip conditions: if IBANs/account numbers become in-scope, add a mod-97 check —
the same shape of argument.
Evidence: `tests/test_normalize_pii.py::TestLuhn`, and `ANY_PAN`/`ANY_SSN` rules
holding 100% recall with 0% deferral in the shifted track.

---

### D-5: Character n-gram logistic regression for tier 1

Context: paraphrase coverage without shipping a model download, and thresholds
that can be defended.

Options: transformer embeddings (best in-distribution accuracy; ~100MB+ download,
GPU-friendly, hard to calibrate, breaks the offline/3-minute constraint);
TF-IDF word n-grams (fragile under ASR spelling noise); **char 3-5-grams +
logistic** (robust to spelling noise, trains in ~1s, coefficients inspectable);
rules only (measured: 70% false alarms in-distribution).

Chosen: char n-grams + logistic, one shared space, one score per event.
Why: 1s training and a single sparse matmul per call keep the 3-minute mandate
and the offline guarantee; the linear form is explainable per feature.
Rejected: embeddings (dependency weight, calibration cost, offline risk).
Flip conditions: if the out-of-wording recall (<50% for lexical events) is
unacceptable *and* the reviewer accepts a ~50MB artefact, add an embedding tier
as tier 1.5 behind the same interface.
Evidence: `bench/out/bench.json`, `out/eval.json` (`tier1.events.*.calibration`).

---

### D-6: Threshold selection from out-of-fold ROC with an explicit FP budget

Context: any threshold is a policy, and a threshold tuned on the test set is a
lie. Events differ in base rate by three orders of magnitude.

Options: 0.5 (arbitrary); F1-optimal (imports the class balance into a
compliance decision); **highest recall subject to FPR ≤ 1%** (states the
operational cost); human-chosen per event (does not scale, not reproducible).

Chosen: per-event `hi` = highest-recall point with out-of-fold FPR ≤ 1%, `lo` =
same at 5× budget, plus a minimum 0.05 review window.
Why: the FP budget is a business number that a reviewer can argue with; the
minimum window keeps the review path exercised instead of decorative.
Rejected: F1 optimisation (optimises an average nobody owns).
Flip conditions: if review capacity doubles, raise the FPR budget and re-read the
coverage–risk curve.
Evidence: `src/yubi_safety/detect/tier1.py::_thresholds_for`,
`out/eval.json.tier1.*.confusion`.

Known weakness: isotonic is fitted on out-of-fold scores but applied to a model
refit on all data — a mild mismatch, standard practice, stated rather than
hidden.

---

### D-7: A familiarity gate that refuses to certify unseen wording

Context: the out-of-wording measurement showed 6.9% false-clean and 52%
false-alarm with 0% deferral — the model was *confidently wrong*, which no score
threshold can detect.

Options: trust the probability (measured: 6.9% false-clean); always defer on
unknown vocabulary (sound, expensive); **gate on in-vocabulary ratio, threshold
chosen on in-distribution deferral budget** (sound, tunable, honest).

Chosen: gate at `min_familiarity = 0.80`, selected as the most aggressive value
whose in-wording deferral stays ≤5% — chosen *without looking at the shifted
corpus*.
Why: false-clean 6.90% → 0.43% and false-alarm 52.4% → 0.6%, at 54% deferral.
Rejected: threshold-only (measured failure); full deferral (no signal at all).
Flip conditions: if reviewers cost more than a missed breach, lower the
threshold; the sweep is in `out/eval.json.ood_gate.table` so the trade is a
decision, not a discovery.
Risks: familiarity is a crude OOD signal — a caller can speak familiar words in
an unfamiliar pattern. Stated in `docs/WEAK_SPOTS.md`.

---

### D-8: Threads + bounded queue for the stream executor

Context: transport is at-least-once; a duplicate breach is a wrong report; memory
must not scale with input.

Options: `multiprocessing` (real parallelism; per-call pickling cost, heavier
deploy story); `asyncio` (great for I/O-bound sinks; CPU-bound audit still blocks
the loop); **bounded `queue.Queue` + worker threads** (simple, bounded memory,
backpressure) ; single-threaded loop (no isolation between ingest and audit).

Chosen: threads, with dedupe in the single-threaded producer and stateless
workers.
Why: dedupe decisions must be a function of input order, not of thread
scheduling — that is what makes exactly-once testable. Measured consequence: 8
workers are *slower* than 1 (1076 → 603 calls/s) because of the GIL. That is
documented as the 10× bottleneck rather than papered over.
Rejected: multiprocessing for v1 (pickling + no dedupe determinism win);
asyncio (CPU-bound hot loop).
Flip conditions: when sustained load exceeds ~900 calls/s per pod (≈780× the
100k/day average; measured single-worker ceiling 1076/s), move to process replicas with a partitioned queue.

---

### D-9: Synthetic corpus with construction-time truth and disjoint wording

Context: real call recordings cannot be published; labelling by hand still means
we labelled our own test.

Options: hand-labelled small set (unverifiable, irreproducible); train/test on
the same wording (flatters the detector); **generator with injected violations
and disjoint paraphrase families** (reproducible, honest, adversarial).

Chosen: generator emits the script; gold events are the beats it emitted; gold
rule statuses come from the *oracle-tested* monitors over those gold events.
Two tracks: in-wording (memorisation ceiling) and out-of-wording (shift).
Why: makes "clean" and "violation" labels construction facts, and makes
distribution shift a number instead of an adjective.
Rejected: LLM-generated transcripts (nondeterministic, unauditable, and the
generator would be the thing under test).
Flip conditions: with ≥500 real labelled calls, keep this as the regression
suite and add a real-data track; do not replace the generator.
Risks: the noise model is lexical only (digits untouched), so digit
misrecognition is unmeasured — flagged in `docs/WEAK_SPOTS.md`.

---

### D-10: No committed model artefact; `PYTHONPATH=src`; train at build time

Context: reproducibility mandates, a 3-minute end-to-end budget, and a runtime
that must work offline.

Options: commit the pickle (binary in git, breaks on sklearn patch bumps);
train at container start (~1s, still deterministic); **bake the artefact during
`docker build`, train on demand locally** (fast start, reproducible, no binary in
vcs).

Chosen: bake at build; `make run` trains first (1s). No package installation in
the runtime path at all — `PYTHONPATH=src python -m yubi_safety.cli`.
Why: removes an entire class of build failures ("pip install ." needing network
at runtime or a compiler), and keeps the git history text-only.
Rejected: committed `.joblib` (opaque, version-fragile); `pip install -e .` at
runtime (build isolation needs network).
Flip conditions: if a second service needs the package, publish a wheel in CI
instead of using PYTHONPATH.
