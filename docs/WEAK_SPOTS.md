# Weak spots — re-drill this list before the defence

Ordered by "how likely is a panel to find this and how badly does it hurt".
Each entry: the weakness, the honest sentence to say, and the drill to rehearse.

1. **Lexical tier 1 does not generalise.** Event-level recall on the
   *ungated* out-of-wording arm (the right diagnostic: no abstention, so recall
   is pure detection): `AGENT_THREAT` 0.00, `CUSTOMER_DNC` 0.21,
   `AGENT_AI_DISCLOSURE` 0.24.
   *Say:* "A char-ngram model transfers within a wording family, not across
   families with no shared vocabulary. I measured it rather than claimed
   otherwise, and the system's answer is to refuse certification."
   *Drill:* explain why the OOD gate converts this from a silent failure into a
   priced one (54% deferral), and what the embedding tier would change.

2. **The gate is a veto, not a detector.** Familiar words in an unfamiliar
   pattern pass the gate.
   *Say:* "It is a weak signal chosen for auditability; the strong version needs
   an embedding distance I excluded for offline reasons."
   *Drill:* propose the replacement (embedding distance) and the migration path
   (same interface, recalibrate τ on the same in-distribution budget).

3. **The GIL ceiling is real and measured.** 8 workers → 603 calls/s vs 1076 for 1.
   *Say:* "Concurrency here buys I/O overlap and backpressure, not CPU. I report
   the negative result because hiding it would be worse."
   *Drill:* sketch the process-replica design (partition by `call_id`, shared
   ledger, batch inference) and state what breaks first.

4. **The corpus is synthetic.** No overlap, no accents, no true ASR, no
   interrupted speech; 16 scenarios is not a traffic mix.
   *Say:* "It measures error propagation under a stated protocol, not accuracy on
   telephony."
   *Drill:* name the three things a real track would change (recall, threshold
   position, review load) and what stays invariant (monitors, invariants, DSL).

5. **Digit misrecognition is unmeasured.** The noise model never mutates digits
   or digit words, deliberately (it would rewrite the ground truth).
   *Say:* "A spoken PAN under digit-level ASR error is out of scope for the
   generator; I have adversarial tests for corruption but no measured recall."
   *Drill:* propose the experiment (digit-substitution noise + Luhn-constrained
   recovery) and predict the outcome.

6. **Calibration is fitted out-of-fold but applied to the refit model.**
   *Say:* "Standard practice, mild mismatch, and the shifted-track Brier of 0.21
   for the disclosure event is exactly the warning signal I wanted it to emit."

7. **The ledger is per-process.** Replicas duplicate work unless `call_id`
   partitions consistently.
   *Say:* "Single process by design; the sharding key is already the right one."

8. **Policy coverage is illustrative, not regulatory.** Eight rules, one domain.
   *Say:* "The artifact is the DSL and the monitor proofs; the rules are a
   worked example, and the schema is what a risk team edits."

9. **The review queue has no workflow.** No assignment, no SLA, no audit of
   reviewer decisions — deliberately out of scope, and the JSON contract is
   designed for integration rather than competition.

10. **Timestamps are advisory.** Order comes from turn index; monotonicity is
    recorded, never enforced.
    *Say:* "ASR emits non-monotonic stamps; making them authoritative would let a
    timestamp bug change a verdict."

11. **Negation is not handled.** A disclosure like "this is **not** an automated
    call" matches the policy phrase anyway — the negation is invisible to the
    fuzzy matcher.
    *Say:* "The current tier 0 is a phrase matcher, not a semantic parser. There
    is no negation scope. Fixing it requires either a small blacklist of negation
    patterns or a classifier that sees the whole sentence. I have neither."

12. **Cross-turn PII is invisible.** If a card number is split across two agent
    utterances ("the first four digits are 4111" … "and the rest is 1111 1111
    1111"), no single turn contains a Luhn-valid PAN and the detector misses it.
    *Say:* "Detection is per-turn. A cross-turn reconstruction would need a
    windowing buffer and a reassembly heuristic. That is a known extension point.
    No data in the evaluation measures its frequency."

13. **Spoken SSNs are not detected.** The structural SSN detector expects the
    three-two-four digit pattern in contiguous groups. A spoken SSN ("one two
    three, four five, six seven eight nine") is invisible to it. The spelled-PAN
    detector covers spoken PANs only.
    *Say:* "I built the spoken-PAN detector because card numbers were the
    priority. The same approach extends to SSNs — add the digit words to the
    pattern — but I did not implement it. The generator also never emits spoken
    SSNs, so I cannot measure the gap."

14. **Spaced-letter and leetspeak obfuscation passes.** Abbreviations written
    with spaces between letters or digit homoglyphs (e.g., "C A R D", "C4RD")
    are not normalised beyond NFKC folding. The matcher does not recover them.
    *Say:* "Standard obfuscation. Mitigated by the OOD gate deferring the call;
    the question is whether the human reviewer catches it. No benchmarked recall."

15. **Non-English text fails closed via an explicit heuristic (not a language tagger).**
    Devanagari, CJK, Arabic and other non-Latin scripts are flattened to empty
    strings by the per-turn normaliser (``[a-z0-9]`` keep). The detection engine
    checks ``has_normalization_loss()`` per turn — if >15% of content characters
    are non-ASCII and <10% survive normalisation, every event on that turn is
    marked undetermined. This is not a language tagger (it does not know Hindi
    from Arabic); it is a single binary heuristic keyed to the normaliser's
    own blind spot.
    *Say:* "We detect normalisation loss as a per-turn flag and refuse to
    certify those turns. It works for Indian-language content, but the
    detection is a heuristic (non-ASCII-char ratio) rather than a language
    
    tagger. An explicit language-identification tier would be the right fix
    for a multilingual production deployment."
    *Drill:* propose adding polyglot or langid as an optional tier-0 gate.

## Rehearsal order (do these five first)

1. Whiteboard `precedence` / `bounded_response` / `chain_precedence` semantics
   from memory, then open `monitors.py` and diff.
2. Explain the abstention-soundness property and the bug it found (greedy +
   partial information).
3. Walk the three-tier cost argument with the in-wording ablation numbers.
4. Explain why `clean` is a proof obligation, and what "review" costs.
5. Defend the negative scaling result and the process-replica fix.
