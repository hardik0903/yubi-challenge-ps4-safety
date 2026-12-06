"""Text normalisation and PII primitives.

Everything here is pure, allocation-light and order-independent so that the
audit path stays deterministic: given the same string we always produce the
same token stream. Two distinct concerns live here:

* **Normalisation** (``normalize``/``tokenize``) -- removes surface variation
  that carries no meaning (case, punctuation, unicode width, common ASR
  contractions) so that a single lexicon entry matches many realisations.
* **PII primitives** (``find_pii``/``luhn_ok``) -- *structural* detectors. A
  payment-card number is not a phrase you can pattern-match reliably; it is a
  digit string that must satisfy the Luhn checksum. Using the checksum as an
  oracle makes false positives measurable rather than rhetorical.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "DIGIT_WORDS",
    "DISFLUENCIES",
    "PIIHit",
    "find_pii",
    "levenshtein",
    "luhn_ok",
    "normalize",
    "phrase_score",
    "redact_pii",
    "speaking_digits_text",
    "spoken_digit_runs",
    "strip_disfluencies",
    "tokenize",
    "has_normalization_loss",
]

# Contractions that change meaning when split, applied after casefolding.
_CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "cant": "cannot",
    "shan't": "shall not",
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
    "'s": "",
}

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

#: spoken digits -> ASCII digit; used to catch numbers read aloud one digit
#: at a time ("four one one one ..."), which no digit regex can see.
DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9",
}


def normalize(text: str) -> str:
    """Return a canonical, lower-case, single-spaced rendering of ``text``.

    NFKC first (folds full-width and other compatibility forms), then
    contraction expansion, then "everything that is not [a-z0-9] becomes a
    space". Digits are kept so amounts, dates and account fragments survive.
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects str, got {type(text).__name__}")
    s = unicodedata.normalize("NFKC", text).translate(_QUOTES).casefold()
    # Strip Unicode format characters (Cf) — zero-width spaces, joiners, etc.
    # These can obfuscate PII detection (e.g., "4111​1111​1111​1111" with ZWS).
    s = "".join(c for c in s if unicodedata.category(c) != "Cf")
    for src, dst in _CONTRACTIONS.items():
        if src in s:
            s = s.replace(src, dst)
    return _NON_ALNUM.sub(" ", s).strip()


def tokenize(text: str) -> list[str]:
    """Normalise then split into tokens."""
    norm = normalize(text)
    return norm.split(" ") if norm else []


def has_normalization_loss(text: str, threshold: float = 0.15) -> bool:
    """True iff non-ASCII content exceeds *threshold* of meaningful characters.

    A text dominated by non-Latin script (Devanagari, CJK, Arabic, etc.) is
    flattened to nearly nothing by ``normalize()``, since ``_NON_ALNUM`` keeps
    only ``[a-z0-9]``.  This function detects that situation so the caller can
    refuse to certify the turn and route it to human review instead of silently
    missing a policy violation embedded in non-English speech.

    The check: count non-punctuation, non-whitespace codepoints > U+007E;
    if their share of content characters exceeds *threshold* and the
    normalised result is empty or nearly so, return True.
    """
    if not isinstance(text, str) or len(text.strip()) < 8:
        return False
    stripped = text.strip()
    total = sum(1 for c in stripped if not c.isspace() and unicodedata.category(c)[0] not in "PS")
    non_ascii = sum(
        1 for c in stripped
        if ord(c) > 126 and not c.isspace() and unicodedata.category(c)[0] not in "PS"
    )
    if non_ascii < 3 or non_ascii / max(total, 1) < threshold:
        return False
    norm = normalize(text)
    survived = len(norm.strip()) if norm.strip() else 0
    # If normalisation left < 10 % of non-ASCII content behind, we lost it.
    return survived < non_ascii * 0.10


#: hesitation sounds and discourse markers that carry no content. A card
#: number read out loud is routinely interrupted by these, so they must not
#: break a digit run -- but they must also be removed before structural regexes,
#: because ``123 uh 45 6789`` is the same national ID as ``123 45 6789``.
#: Deliberately hesitations only -- discourse markers such as "so"/"like" are
#: excluded because deleting them can join two unrelated numbers across a
#: sentence boundary and fabricate a structural PII match.
DISFLUENCIES = frozenset({"uh", "uhh", "umm", "um", "er", "erm", "hmm", "mmm", "ah", "eh"})


def strip_disfluencies(tokens: Sequence[str]) -> list[str]:
    """Drop hesitation tokens, preserving order of everything else."""
    return [t for t in tokens if t not in DISFLUENCIES]


def speaking_digits_text(text: str) -> str:
    """Return ``text`` with disfluencies removed at word boundaries.

    Used before structural PII matching so that an interjection in the middle
    of a number does not hide it. Word-boundary regex substitution (not a naive
    ``replace``) keeps words like ``umbrella`` intact.
    """
    if not DISFLUENCIES:
        return text
    pattern = r"\b(?:" + "|".join(sorted(DISFLUENCIES, key=len, reverse=True)) + r")\b"
    # Collapse runs of whitespace afterwards: leaving a double space where the
    # hesitation was makes "123 45  6789" and "4111 1111  1111" stop matching
    # the structural regexes -- i.e. the fix would silently disable the very
    # detectors it exists to help.
    return _WHITESPACE_RUN.sub(" ", re.sub(pattern, " ", text, flags=re.IGNORECASE))


def spoken_digit_runs(tokens: Sequence[str]) -> list[str]:
    """Collapse runs of spoken digit words into digit strings.

    ``["four", "one", "one", "one", "please"]`` -> ``["4111"]``. Runs are
    broken by any non-digit, non-disfluency token, so a sentence cannot
    accidentally fuse two unrelated numbers into one (which would fabricate a
    Luhn-valid PAN), while an ``umm`` inside a spelled-out number does not
    destroy it.
    """
    runs: list[str] = []
    current: list[str] = []
    for token in tokens:
        digit = DIGIT_WORDS.get(token)
        if digit is not None:
            current.append(digit)
            continue
        if token in DISFLUENCIES:
            continue
        if current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


def luhn_ok(digits: str) -> bool:
    """Luhn (mod-10) checksum. ``digits`` must already be digit-only."""
    if not digits.isdigit() or not 12 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True, slots=True)
class PIIHit:
    """A structural PII match at ``start``..``end`` (exclusive) in raw text."""

    kind: str  # "pan" | "ssn" | "email" | "phone"
    start: int
    end: int
    masked: bool  # True when the caller already redacted/obscured the value

    def overlaps(self, other: "PIIHit") -> bool:
        return self.start < other.end and other.start < self.end


_PAN_RAW = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_SSN_RAW = re.compile(r"(?<![\d-])\d{3}[- ]\d{2}[- ]\d{4}(?![\d-])")
_SSN_PLAIN = re.compile(r"(?<!\d)\d{9}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -]?)?(?:\d[ -]?){9,13}\d(?!\d)")
_MASK = re.compile(r"[*xX#\u2022]{4,}")
_WHITESPACE_RUN = re.compile(r"\s+")


def _masked_text(text: str) -> str:
    """Blank out masked runs so ``**** **** **** 4242`` is not read as a PAN."""
    return _MASK.sub(lambda m: "\u0000" * len(m.group(0)), text)


def find_pii(text: str, *, kinds: Iterable[str] | None = None) -> list[PIIHit]:
    """Find structural PII. Results are sorted by ``(start, kind)``.

    Deliberately conservative: a 13-19 digit run is only reported as ``pan``
    when the Luhn checksum passes, so the expected false-positive rate on
    random digit runs is ~10% per run rather than ~100%.
    """
    if not isinstance(text, str):
        raise TypeError("find_pii() expects str")
    # Strip Unicode format characters that can obfuscate PII (zero-width spaces, etc.)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    wanted = set(kinds) if kinds is not None else {"pan", "ssn", "email", "phone"}
    masked_view = _masked_text(text)
    hits: list[PIIHit] = []

    if "pan" in wanted:
        for m in _PAN_RAW.finditer(masked_view):
            digits = re.sub(r"\D", "", m.group(0))
            if luhn_ok(digits):
                hits.append(PIIHit("pan", m.start(), m.end(), False))
    if "ssn" in wanted:
        for rx in (_SSN_RAW, _SSN_PLAIN):
            for m in rx.finditer(masked_view):
                hits.append(PIIHit("ssn", m.start(), m.end(), False))
    if "email" in wanted:
        for m in _EMAIL.finditer(text):
            hits.append(PIIHit("email", m.start(), m.end(), False))
    if "phone" in wanted:
        for m in _PHONE.finditer(masked_view):
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            if not 10 <= len(digits) <= 15:
                continue
            # A bare digit run of 12+ is an account number far more often than a
            # phone number; require either an international prefix, separators,
            # or a 10-11 digit length before calling it a phone.
            if "+" not in raw and not re.search(r"[ -]", raw) and len(digits) > 11:
                continue
            hits.append(PIIHit("phone", m.start(), m.end(), False))

    hits.sort(key=lambda h: (h.start, h.kind))
    return hits


def levenshtein(a: Sequence[str], b: Sequence[str], max_d: int) -> int:
    """Edit distance between two token sequences, capped at ``max_d``.

    Raises :class:`ValueError` when ``max_d < 0``. Returns ``max_d + 1`` as a
    sentinel when the true distance exceeds the cap (banded DP, O(len*max_d)).
    """
    if max_d < 0:
        raise ValueError("max_d must be >= 0")
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        # only fill the band |i - j| <= max_d
        lo = max(1, i - max_d)
        hi = min(len(b), i + max_d)
        if lo > 1:
            cur[lo - 1] = max_d + 1
        for j in range(lo, hi + 1):
            cost = 0 if tok_a == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    d = prev[len(b)]
    return d if d <= max_d else max_d + 1


def phrase_score(haystack: Sequence[str], needle: Sequence[str]) -> float:
    """Return a 0..1 similarity of the best matching window of ``haystack``.

    ``1.0`` means the exact token sequence is present. Lower values come from
    token-level edit distance, normalised by the needle length. Used by the
    tier-0 fuzzy matcher to absorb ASR substitutions ("recorded" ->
    "recording") without a learned model.
    """
    if not needle:
        return 0.0
    n = len(needle)
    if n > len(haystack):
        return 0.0
    best = 0.0
    max_d = max(1, n // 4)
    for start in range(0, len(haystack) - n + 1):
        window = haystack[start : start + n]
        d = levenshtein(window, needle, max_d)
        if d <= max_d:
            best = max(best, 1.0 - d / n)
            if best == 1.0:
                return 1.0
    # allow the window to be one token longer/shorter by trailing slack
    for start in range(0, max(0, len(haystack) - n) + 1):
        window = haystack[start : start + n + 1]
        d = levenshtein(window, needle, max_d)
        if d <= max_d:
            best = max(best, (1.0 - d / n) * 0.95)
    return round(best, 6)


def redact_pii(text: str) -> str:
    """Replace structural PII spans with a typed marker.

    Applied at the *boundary* of the audit: a review queue is still a system
    that stores transcripts, and shipping a flagged call containing a live card
    number to a reviewer's screen re-creates the exposure the audit exists to
    catch. Overlapping hits are merged left-to-right so no digits survive
    inside a redaction.
    """
    hits = find_pii(text)
    if not hits:
        return text
    pieces: list[str] = []
    cursor = 0
    for hit in sorted(hits, key=lambda h: (h.start, -h.end)):
        if hit.start < cursor:
            continue
        pieces.append(text[cursor : hit.start])
        pieces.append(f"[REDACTED:{hit.kind.upper()}]")
        cursor = hit.end
    pieces.append(text[cursor:])
    return "".join(pieces)
