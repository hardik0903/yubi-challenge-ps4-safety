# Explain-it-or-simplify — the four pieces that carry the system

If you can defend these four functions, you can defend the project. Each
section: what the code does, why it is written that way, and the sentence to say
out loud.

---

## 1. `policy/monitors.py::_precedence` — ordering is strict

```python
for t in _occ(occ, rule.then):            # each consequent occurrence
    if any(f < t for f in first_hits):    # a known antecedent before it
        continue
    if any(u < t for u in first_amb):     # an unresolved one before it
        unresolved.append(...)            # -> undetermined
        continue
    violations.append(...)                # -> violated
```

*Why strict `<`:* same-turn co-occurrence cannot establish that the customer
heard the disclosure first; the conservative reading is the one a regulator
takes. Tested by `test_precedence_is_strict_about_same_turn`.

*Why `violated` wins:* one provable breach is not made uncertain by another
event's ambiguity. Tested by `test_provable_violation_outranks_ambiguity`.

*Say:* "Precedence is a universal over the consequent occurrences: for every
`then` there must exist a `first` strictly earlier; if the only candidate is
unresolved the rule is undetermined, not satisfied."

---

## 2. `policy/monitors.py::_chain_precedence` — the subtle one

Greedy earliest-match is optimal for "does an ordered subsequence exist" **only
when the trace is fully known**. With unresolved occurrences it is not, because
consuming a *known* antecedent early can crowd out the slot an *unknown* one
would have filled:

```
known:   E_ONE@3, E_TWO@2      then E_THEN@5
unknown: E_ONE@1               (if real, the sequence completes: 1 then 2)
```

Greedy fails at `E_TWO` (nothing between 3 and 5) and would report `violated`
from *missing data*. The fix is one line of conservatism — any unresolved
antecedent before the consequent blocks the verdict:

```python
ambiguous = any(u < trigger for a in rule.sequence for u in _undet(undet, a))
```

*Found by:* `test_abstention_never_increases_certainty` on a fresh seed.
*Pinned by:* `test_chain_precedence_unknown_antecedent_cannot_prove_violation`.

*Say:* "This is the difference between 'we proved it' and 'we could not find it',
and the property test caught me getting it wrong."

---

## 3. `detect/engine.py::Detector.detect` — the three-way decision

Per (event, turn) pair, evaluated in this order:

1. exact tier-0 hit → **hit** (deterministic, no model involved);
2. tier-1 score ≥ `hi`, and the wording is familiar → **hit**;
3. tier-0 score ≥ `lo` → **ambiguous** (near-miss, so no clean verdict);
4. unfamiliar wording → **ambiguous** (the model's opinion is not evidence);
5. tier-1 score ≥ `lo` → **ambiguous**;
6. otherwise → **miss**.

Two properties to defend:

* **Batch, don't loop the model.** One `predict()` per call over all candidate
  turns; the engine scores `X @ W.T` once, then walks the matrix.
* **Ambiguity is attributed, not global.** An unresolved `AGENT_AI_DISCLOSURE`
  only blocks rules that read it — which is why an uncertain disclosure on a call
  that never asks for money stays `clean`
  (`test_invariant_i4_ambiguous_event_without_a_reader_stays_clean`).

*Say:* "Tier 0 can only assert; tier 1 can assert or abstain; nothing can clear a
turn it did not understand."

---

## 4. `detect/tier1.py::_thresholds_for` — an operating point, not a guess

```python
ok = np.nonzero(fpr <= budget)[0]
best = max(ok, key=lambda i: (tpr[i], thr[i]))   # max recall, then max threshold
return float(min(thr[best], 1.0))
```

Three things worth explaining:

* **Why not `max(thr[ok])`?** `roc_curve` includes `+inf` as the strictest
  threshold; taking the maximum yields `inf`, clamps to 1.0, and silently
  disables the event. This was incident #8 in `AI_AUDIT.md`.
* **Why out-of-fold?** Thresholds fitted on the same predictions the model
  produced in-sample are optimistic; OOF scores are not.
* **Why a minimum band width?** On separable data every FP budget lands on the
  same threshold and `lo == hi`, which leaves the review path untested and
  unused. The 0.05 floor is an operational choice, stated as such in the code.

*Say:* "The budget is a business number I expose; the curve lets a reviewer pick
a different point without retraining."

---

## Also be ready for: `pipeline/stream.py` dedupe

Deduplication happens in the **producer** (single thread, input order), never in
a worker. That is what makes "processed once" a deterministic function of input
rather than a race — and it is why `conflicting payloads are rejected` instead of
silently resolved. Workers own no shared mutable state, so worker count cannot
change a verdict (`test_invariant_i3_worker_count_does_not_change_verdicts`,
1/2/4/8).
