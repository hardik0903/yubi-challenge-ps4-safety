# AI assistance audit log

Truthful running log. The assistant was Claude (Anthropic) inside VS Code
(`code-pi`), driving the shell, the editor and the test runner; the human
(Hardik Pandey) set direction, chose the problem, and reviewed each change.
Incidents are recorded in the order they occurred, including the ones that were
found *by tests written minutes earlier*, because that is what makes the log
credible.

| # | Task | What the AI produced | Flaw found | How it was diagnosed | Fix | Regression test |
|---|---|---|---|---|---|---|
| 1 | Policy DSL, first draft | A `chain` pattern meaning "these events must occur in this order" | Semantically wrong: applied unconditionally, every call that never quoted a balance counted as breaking "verify before balance" | Corpus sanity print: 135 of 400 `clean_*` scenarios were labelled `violation`, all from `R07` | Replaced with `chain_precedence`: the ordered antecedents are required only *before* a consequent that actually occurs | `tests/test_monitors_oracle.py::test_chain_precedence_*`, generator label-consistency tests |
| 2 | Tier-1 model | One `CalibratedClassifierCV` per event | 27 vectorisations + 27 logistic passes per call; p99 270 ms, 25 calls/s | `make bench`, then reading the per-call latency distribution | One shared TF-IDF space + `X @ W.T`, isotonic fitted on out-of-fold scores | `bench/out/bench.json` (p99 1.38 ms, median of 3), `test_training_is_deterministic` |
| 3 | Training report | `"oof_ap": float("nan")` for events with a single class | The report is written with `allow_nan=False`, so a degenerate event would crash `make train` at *write* time — after silently succeeding at fit time | Reading the writer path while adding the strict-JSON test | Use `None` (JSON `null`) and make `_average_precision` return `float | None` | `test_degenerate_event_is_disabled_not_guessed` (now also exercises the writer) |
| 4 | Disfluency stripper | `re.sub` removing filler words before PII regexes | Left a double space, so `123 45  6789` stopped matching the SSN pattern the stripping existed to help — the fix silently disabled the detector | In-wording `ANY_SSN` recall 0.957 with 4 misses, all containing a hesitation | Collapse whitespace runs after stripping | `test_hesitations_do_not_hide_pii`, `test_strip_keeps_word_boundaries` |
| 5 | Test fixture | Hand-typed `PAN_SPOKEN = "four one one one ×4"` | Spells `4111 4111 4111 4111`, not `4111 1111 1111 1111`; not Luhn-valid, so the spelled-out scenario could never be detected | In-wording `R05` recall 0.68 with exactly the spelled-out misses | Derive the spoken form from the numeric fixture by inverse digit map | `test_full_pan_spelled_out_is_luhn_valid` |
| 6 | Tier-0 candidate gate | `min_overlap` pre-filter using a token *set* | Unsound for phrases with repeated tokens ("no no no" shares one distinct type with a window that truly contains three) — the gate could reject a real match | Property test `test_gate_never_rejects_a_containing_window` failed on `alpha alpha alpha` | Multiplicity-aware bound (`sum(min(count_needle, count_window))`) | same property test (2 property tests) |
| 7 | `chain_precedence` monitor | Greedy earliest-match over antecedents | Unsound under partial information: a *known* antecedent chosen greedily can occupy the slot an *unknown* one needed, "proving" a violation from missing data | `test_abstention_never_increases_certainty` found a counterexample on a fresh random seed | Any unresolved antecedent before the consequent blocks a `violated` verdict | `test_chain_precedence_unknown_antecedent_cannot_prove_violation` |
| 8 | Model training | `hi = np.max(thr[ok])` in threshold selection | `roc_curve` returns `+inf` as the strictest threshold, so `hi` became 1.0 and every event was silently disabled ("0/9 trainable") | Debug script printing the ROC slice at the FP budget boundary | Choose `argmax(recall)` subject to the FP budget, over finite thresholds ≤1 | `test_degenerate_event_is_disabled_not_guessed` |
| 9 | Ingestion | `meta_raw = raw.get("meta") or {}` | `"meta": []` was silently treated as absent instead of rejected — a strictness hole at the boundary | `test_invariant_i5_malformed_input_never_raises` accounting identity failed (57 ≠ 70 rejected) | Explicit `is None` check, then `isinstance(Mapping)` | same test |
| 10 | Tier-1 persistence | Stored fitted `CalibratedClassifierCV` per event in the artefact | If the sklearn patch version moves, unpickling silently changes probabilities — thresholds were fitted in the OOF space, not the refit space | Code review of the save/load path | Store coefficients + isotonic maps only; document the mismatch as a known limitation | `test_save_load_round_trip` |
| 11 | Container packaging | `RUN python -m yubi_safety.cli train --model-dir /app/models` in the Dockerfile | `--model-dir` was registered only on the top-level parser, so it worked before the subcommand and failed after it — the image build died at step 9 with `unrecognized arguments` | `docker build` itself (first time the container path was ever executed) | Register the three global options on the subparsers too, with `argparse.SUPPRESS` defaults so a value given *before* the subcommand is not overwritten | `tests/test_docs.py::test_cli_accepts_global_options_before_and_after_the_subcommand` |

## What the AI was *not* allowed to do

* Invent benchmark numbers — every figure in `SUBMISSION.md` is read out of
  `out/eval.json` / `bench/out/bench.json`, which the commands regenerate.
* Tune a threshold on test data. Incident #8's replacement rule is explicitly
  "highest recall subject to an out-of-fold FP budget", and the OOD gate (D-7)
  is selected on in-distribution data only.
* Add a dependency to make a number look better. Two proposals were rejected:
  embeddings for tier 1 (breaks offline/3-minute) and `pytest-timeout`
  (hides the hang instead of fixing it).

Note on #11: `make run` and the whole test suite were green before this — the
defect was only reachable through the *packaging* path. That is the argument for
executing the container build before submission rather than reasoning about it.

## Rejected AI suggestions and why

| Suggestion | Why rejected |
|---|---|
| Use an LLM judge on every call | 100k calls/day × tokens is unaffordable, nondeterministic, and fails the offline mandate; kept as tier 2 escalation only |
| Random k-fold split for evaluation | Leakage: same paraphrase family in train and test inflates recall |
| Commit the trained model | Binary in git, version-fragile; regenerating takes 1 s |
| `multiprocessing` for the stream executor | Per-call pickling plus loss of single-threaded dedupe determinism; GIL limit documented instead |
| "Add `pytest-timeout` so CI stops hanging" | The hang was a real deadlock (worker error path); masking it would have hidden incident #8 |
