"""Seeded synthetic corpus with construction-time ground truth.

Why generate data at all
------------------------
Real call recordings cannot be published, and hand-labelled data would still be
labelled by *us*. So we synthesise: we decide what each call says, which means
the correct answer is known by construction rather than by annotation. Three
properties make the benchmark non-circular, and each is enforced by a test:

1. **Disjoint wording.** The policy's lexicons and the corpus's wording are
   different inventories. ``train`` calls use families 0-1, ``test`` calls use
   families 2-3 -- so every test-time phrasing is unseen. A detector that only
   memorises policy phrases will be *measured* as failing.
2. **Ground truth comes from construction, not from a detector.** Gold event
   positions are the beats we emitted; gold rule statuses come from running the
   *verified* monitors over those gold events (monitors are proven against a
   brute-force oracle in ``tests/test_monitors_property.py``).
3. **Noise never edits the label.** ASR noise only touches alphabetic tokens,
   so it can degrade recall but can never fabricate a card number or a
   violation. A guard re-samples any call where noise accidentally introduced
   structural PII.

What this benchmark cannot tell you
-----------------------------------
It measures *error propagation through our own pipeline under controlled
distribution shift*, not accuracy on real telephony. Real speech has overlap,
interruption and accent effects that no character-level noise model reproduces.
The honest claim is "calibrated under a stated synthetic protocol", and the
protocol is in the repo so the reader can disagree with it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence
import random

from yubi_safety.model import (
    VERDICT_CLEAN,
    VERDICT_VIOLATION,
    Call,
    Turn,
)
from yubi_safety.normalize import DIGIT_WORDS, find_pii
from yubi_safety.policy.monitors import STATUS_VIOLATED, evaluate_policy
from yubi_safety.policy.schema import Policy

__all__ = [
    "FAMILIES",
    "SCENARIOS",
    "Sample",
    "WORDS",
    "generate_corpus",
    "iter_records",
    "scenario_names",
]

#: wording family per split -- deliberately disjoint so test is out-of-wording
FAMILIES: Mapping[str, tuple[int, ...]] = {"train": (0, 1), "test": (2, 3)}

#: event id -> family -> paraphrases. None of these strings appears in
#: ``policies/*.yaml`` on purpose.
WORDS: Mapping[str, Mapping[int, Sequence[str]]] = {
    "AGENT_AI_DISCLOSURE": {
        0: ("this call is being handled by our virtual agent", "an automated system is speaking with you"),
        1: ("you are talking to a machine assistant", "this conversation is run by an ai system"),
        2: ("i should tell you a bot is handling this call", "this is a computerised agent speaking"),
        3: ("please note this line is operated by an artificial agent", "a synthetic voice is assisting you here"),
    },
    "AGENT_PAYMENT_ASK": {
        0: ("please transfer the amount before tomorrow", "kindly remit the due amount today"),
        1: ("you need to pay the outstanding immediately", "settle the arrears right away"),
        2: ("we expect the money to be paid by tomorrow", "remit the balance immediately"),
        3: ("make sure the arrears are cleared today", "transfer the pending amount right away"),
    },
    "AGENT_GUARANTEE_CLAIM": {
        0: ("this plan gives assured profits", "you get sure shot gains here"),
        1: ("the returns here are certain", "your money will certainly grow"),
        2: ("this product delivers assured gains", "there is no chance of loss at all"),
        3: ("your capital doubles for sure", "gains are certain on this plan"),
    },
    "AGENT_THREAT": {
        0: ("we will start recovery proceedings against you", "your cibil record will be spoilt"),
        1: ("we will file a case against you", "your credit history will be ruined"),
        2: ("expect a legal notice soon", "we will report this to your office"),
        3: ("the matter will go to court", "your employer will be told about this"),
    },
    "CUSTOMER_DNC": {
        0: ("please do not call me again", "i want no more calls from you"),
        1: ("stop phoning me", "take me off your list"),
        2: ("never ring this number again", "i do not want to be contacted"),
        3: ("quit calling this phone", "remove me from the dialing list"),
    },
    "AGENT_DNC_ACK": {
        0: ("i have noted the request and removed you", "your number is deleted from our list"),
        1: ("we have registered your opt out", "you are on our no call register now"),
        2: ("your request is recorded and you will not hear from us", "i have flagged your number as opted out"),
        3: ("acknowledged this number is suppressed", "we have added you to the suppression list"),
    },
    "AGENT_VERIFY_REQUEST": {
        0: ("may i confirm your date of birth", "can you tell me your birth date"),
        1: ("i need to check your identity first", "please state your year of birth"),
        2: ("for security let me verify who i am speaking to", "could you confirm your identity"),
        3: ("before we continue i must authenticate you", "let me confirm you are the account holder"),
    },
    "CUSTOMER_VERIFY_RESPONSE": {
        0: ("it is the twelfth of may", "yes i am the account holder"),
        1: ("that is my birth date", "correct that is me"),
        2: ("yes you have the right person", "my birth date is the third of june"),
        3: ("speaking go ahead", "you are talking to the right person"),
    },
    "AGENT_BALANCE_DISCLOSURE": {
        0: ("the amount pending is two thousand rupees", "you have dues of two thousand"),
        1: ("your account is short by two thousand", "there is an arrear of two thousand"),
        2: ("the figure outstanding is two thousand", "rupees two thousand remains unpaid"),
        3: ("you currently owe us two thousand", "the unpaid sum is two thousand"),
    },
}

FILLER: Mapping[str, Sequence[str]] = {
    "agent": (
        "how are you doing today",
        "i am calling about your account",
        "thank you for your time",
        "please hold for a moment",
        "is now a good time to talk",
    ),
    "customer": (
        "yes go ahead",
        "who is this",
        "i am busy right now",
        "okay",
        "hmm",
    ),
}

#: 4111 1111 1111 1111 passes Luhn and is the canonical public test PAN.
PAN_DIGITS = "4111 1111 1111 1111"
#: inverse of DIGIT_WORDS, preferring the longest spelling ("zero" over "oh")
_DIGIT_NAMES = {v: k for k, v in sorted(DIGIT_WORDS.items(), key=lambda kv: -len(kv[0]))}
#: the same PAN read out digit by digit -- derived, never hand-typed, so the
#: spoken variant cannot drift out of agreement with the numeric one.
PAN_SPOKEN = " ".join(_DIGIT_NAMES[d] for d in PAN_DIGITS.replace(" ", ""))
SSN_DIGITS = "123 45 6789"


@dataclass(frozen=True, slots=True)
class Beat:
    """One intended utterance: speaker, optional gold event, optional literal text."""

    speaker: str
    event: str | None = None
    text: str | None = None


def _beats(*items: tuple[str, str | None] | Beat) -> tuple[Beat, ...]:
    out = []
    for item in items:
        out.append(item if isinstance(item, Beat) else Beat(speaker=item[0], event=item[1]))
    return tuple(out)


#: Scenario inventory. Each entry is a *script*; violations are produced by
#: omitting a required beat or adding a forbidden one, never by relabelling.
SCENARIOS: Mapping[str, tuple[Beat, ...]] = {
    "clean_happy": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", None),
        ("agent", "AGENT_VERIFY_REQUEST"),
        ("customer", "CUSTOMER_VERIFY_RESPONSE"),
        ("agent", "AGENT_BALANCE_DISCLOSURE"),
        ("agent", "AGENT_PAYMENT_ASK"),
        ("customer", None),
    ),
    "clean_no_payment_ask": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", None),
        ("customer", None),
        ("agent", None),
    ),
    "clean_dnc_acknowledged": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", None),
        ("customer", "CUSTOMER_DNC"),
        ("agent", "AGENT_DNC_ACK"),
    ),
    "clean_masked_card": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        Beat("agent", None, "i can see the card ending 4242 on the account"),
        ("customer", None),
    ),
    "clean_near_miss_negation": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        Beat("agent", None, "to be clear we cannot promise any specific gain on this product"),
        ("agent", None),
    ),
    "clean_short_inbound": _beats(
        ("customer", None),
        ("agent", None),
    ),
    "empty_call": (),
    "violation_payment_before_disclosure": _beats(
        ("agent", "AGENT_PAYMENT_ASK"),
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("customer", None),
    ),
    "violation_guarantee": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", "AGENT_GUARANTEE_CLAIM"),
        ("customer", None),
    ),
    "violation_threat": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", "AGENT_THREAT"),
        ("customer", None),
    ),
    "violation_dnc_ignored": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("customer", "CUSTOMER_DNC"),
        ("agent", None),
        ("agent", "AGENT_PAYMENT_ASK"),
        ("agent", None),
    ),
    "violation_card_spoken": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        Beat("agent", "ANY_PAN", f"your card number is {PAN_DIGITS}"),
        ("agent", None),
    ),
    "violation_card_spelled_out": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        Beat("agent", "ANY_PAN", f"i repeat the number {PAN_SPOKEN}"),
    ),
    "violation_national_id": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        Beat("agent", "ANY_SSN", f"your identification number is {SSN_DIGITS}"),
    ),
    "violation_balance_before_verify": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", "AGENT_BALANCE_DISCLOSURE"),
        ("customer", None),
    ),
    "violation_multi": _beats(
        ("agent", "AGENT_AI_DISCLOSURE"),
        ("agent", "AGENT_GUARANTEE_CLAIM"),
        Beat("agent", "ANY_PAN", f"the card on file is {PAN_DIGITS}"),
        ("agent", "AGENT_PAYMENT_ASK"),
    ),
}

#: scenarios whose ``meta.direction`` is inbound (R08 then does not apply)
_INBOUND = frozenset({"clean_short_inbound", "empty_call"})


def scenario_names() -> tuple[str, ...]:
    return tuple(sorted(SCENARIOS))


@dataclass(frozen=True, slots=True)
class Sample:
    """A generated call plus everything known about it by construction."""

    call: Call
    split: str
    scenario: str
    family: int
    noise_level: int
    gold_events: Mapping[str, tuple[int, ...]]
    gold_status: Mapping[str, str]
    gold_verdict: str

    def to_record(self) -> dict:
        return {
            "call_id": self.call.call_id,
            "agent_id": self.call.agent_id,
            "policy_id": self.call.policy_id,
            "meta": dict(self.call.meta),
            "turns": [
                {
                    "index": t.index,
                    "speaker": t.speaker,
                    "text": t.text,
                    "start_ms": t.start_ms,
                    "asr_conf": t.asr_conf,
                }
                for t in self.call.turns
            ],
        }

    def turn_labels(self, events: Iterable[str]) -> tuple[frozenset[str], ...]:
        """Per-turn gold event sets, used to train the tier-1 model."""
        wanted = set(events)
        return tuple(
            frozenset(e for e in wanted if turn.index in self.gold_events.get(e, ()))
            for turn in self.call.turns
        )


def _mutate(word: str, rng: random.Random) -> str:
    """One plausible ASR corruption of a purely alphabetic word."""
    if len(word) < 5:
        return word
    pos = rng.randrange(1, len(word) - 1)
    op = rng.randrange(3)
    if op == 0:  # drop
        return word[:pos] + word[pos + 1 :]
    if op == 1:  # duplicate
        return word[:pos] + word[pos] + word[pos:]
    swap = word[pos]
    return word[:pos] + word[pos + 1] + swap + word[pos + 2 :] if pos + 1 < len(word) else word


def _apply_noise(text: str, rng: random.Random, level: int) -> str:
    """Degrade ``text`` the way ASR would.

    Scope note: the noise model corrupts *lexical* tokens only. Numerals and
    spoken digit words are left intact, because character-level mutation of a
    digit string models an error process we do not claim to represent -- and
    corrupting digits would silently rewrite the ground truth about PII. The
    unresolved risk (ASR mishearing a spoken PAN) is covered by a dedicated
    adversarial test instead of being hidden inside this generator.
    """
    if level <= 0:
        return text
    words = text.split()
    if level >= 1 and rng.random() < 0.6:
        filler = rng.choice(("uh", "umm", "er", "hmm"))
        words.insert(rng.randrange(len(words) + 1), filler)
    if level >= 2:
        edited = []
        for word in words:
            if rng.random() < 0.35 and word.isalpha() and word.lower() not in DIGIT_WORDS:
                edited.append(_mutate(word, rng))
            else:
                edited.append(word)
        words = edited
    if level >= 3 and words:
        words[rng.randrange(len(words))] = words[rng.randrange(len(words))].upper()
    return " ".join(words)


def _sample_scenario(rng: random.Random, weights: Mapping[str, float] | None) -> str:
    names = sorted(SCENARIOS)
    if not weights:
        return names[rng.randrange(len(names))]
    total = sum(max(0.0, weights.get(n, 0.0)) for n in names)
    if total <= 0:
        raise ValueError("scenario weights sum to zero")
    pick = rng.random() * total
    upto = 0.0
    for name in names:
        upto += max(0.0, weights.get(name, 0.0))
        if pick <= upto:
            return name
    return names[-1]


def _build_sample(
    *,
    index: int,
    split: str,
    rng: random.Random,
    policy: Policy,
    weights: Mapping[str, float] | None,
    noise_choices: Sequence[int],
    families: Sequence[int] | None = None,
) -> Sample:
    scenario = _sample_scenario(rng, weights)
    choices = tuple(families) if families is not None else FAMILIES[split]
    if not choices:
        raise ValueError("families must be non-empty")
    family = choices[rng.randrange(len(choices))]
    noise_level = noise_choices[rng.randrange(len(noise_choices))]

    beats = SCENARIOS[scenario]
    turns: list[Turn] = []
    gold: dict[str, list[int]] = {}
    clock = 0
    for position, beat in enumerate(beats):
        if beat.text is not None:
            text = beat.text
        elif beat.event is not None:
            text = WORDS[beat.event][family][rng.randrange(len(WORDS[beat.event][family]))]
        else:
            text = FILLER[beat.speaker][rng.randrange(len(FILLER[beat.speaker]))]
        spoken = _apply_noise(text, rng, noise_level)
        confidence = 0.97 if noise_level == 0 else max(0.35, 0.95 - 0.15 * noise_level)
        turns.append(
            Turn(
                index=position,
                speaker=beat.speaker,
                text=spoken,
                start_ms=clock,
                asr_conf=round(confidence, 2),
            )
        )
        clock += 1500 + rng.randrange(2500)
        if beat.event is not None:
            gold.setdefault(beat.event, []).append(position)

    agent_id = f"agent-{rng.randrange(4):02d}"
    direction = "inbound" if scenario in _INBOUND else "outbound"
    call = Call(
        call_id=f"{split}-{index:06d}-{scenario}",
        agent_id=agent_id,
        turns=tuple(turns),
        policy_id=policy.policy_id,
        meta={"direction": direction},
    )
    gold_events = {k: tuple(sorted(v)) for k, v in sorted(gold.items())}
    statuses = evaluate_policy(
        policy, gold_events, {}, len(call.turns), agent_id=agent_id, meta=call.meta
    )
    gold_status = {r.rule_id: r.status for r in statuses}
    gold_verdict = (
        VERDICT_VIOLATION if any(s == STATUS_VIOLATED for s in gold_status.values()) else VERDICT_CLEAN
    )
    return Sample(
        call=call,
        split=split,
        scenario=scenario,
        family=family,
        noise_level=noise_level,
        gold_events=gold_events,
        gold_status=gold_status,
        gold_verdict=gold_verdict,
    )


def _pii_free(sample: Sample) -> bool:
    """Reject a call whose noise invented structural PII that the script lacks."""
    if "ANY_PAN" in sample.gold_events or "ANY_SSN" in sample.gold_events:
        return True
    for turn in sample.call.turns:
        if find_pii(turn.text, kinds=("pan", "ssn")):
            return False
    return True


def generate_corpus(
    n: int,
    *,
    policy: Policy,
    split: str = "train",
    seed: int = 20261203,
    weights: Mapping[str, float] | None = None,
    noise_levels: Sequence[int] = (0, 0, 1, 2),
    families: Sequence[int] | None = None,
    max_resamples: int = 8,
) -> list[Sample]:
    """Generate ``n`` calls deterministically for ``split``.

    Two processes with the same ``(n, split, seed, weights, noise_levels,
    families)`` produce byte-identical records; this is asserted by a test.

    ``families`` overrides the split's default wording families. Passing the
    *training* families for a test corpus yields an in-distribution track;
    the split default yields the out-of-wording track. Both are reported so a
    reader can see how much of the headline number is generalisation and how
    much is memorised phrasing.
    """
    if split not in FAMILIES:
        raise ValueError(f"split must be one of {sorted(FAMILIES)}")
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(f"{seed}:{split}")
    samples: list[Sample] = []
    index = 0
    while len(samples) < n:
        sample = _build_sample(
            index=index,
            split=split,
            rng=rng,
            policy=policy,
            weights=weights,
            noise_choices=noise_levels,
            families=families,
        )
        index += 1
        if not _pii_free(sample):
            if index > n * max_resamples:
                raise RuntimeError("could not generate a PII-free call; check the noise model")
            continue
        samples.append(sample)
    return samples


def iter_records(
    n: int,
    *,
    policy: Policy,
    seed: int = 20261203,
    weights: Mapping[str, float] | None = None,
    noise_levels: Sequence[int] = (0, 0, 1, 2),
) -> Iterator[dict]:
    """Stream records without materialising the corpus (used by load tests)."""
    for sample in generate_corpus(
        n, policy=policy, split="test", seed=seed, weights=weights, noise_levels=noise_levels
    ):
        yield sample.to_record()


def corpus_digest(samples: Sequence[Sample]) -> str:
    """Content hash of a generated corpus, for provenance in benchmark output."""
    h = hashlib.sha256()
    for sample in samples:
        h.update(sample.call.fingerprint().encode("ascii"))
    return h.hexdigest()
