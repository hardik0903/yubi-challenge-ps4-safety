"""Text normalisation and structural PII detection."""

from __future__ import annotations

import pytest
from collections import Counter

from hypothesis import given
from hypothesis import strategies as st

from yubi_safety.normalize import (
    DIGIT_WORDS,
    DISFLUENCIES,
    find_pii,
    levenshtein,
    luhn_ok,
    normalize,
    phrase_score,
    redact_pii,
    speaking_digits_text,
    spoken_digit_runs,
    strip_disfluencies,
    tokenize,
)
from yubi_safety.policy.schema import MatchSpec

PAN = "4111111111111111"
PAN_SPACED = "4111 1111 1111 1111"


class TestLuhn:
    def test_accepts_known_test_pan(self):
        assert luhn_ok(PAN)

    @pytest.mark.parametrize("digits", [PAN[:-1] + "0", PAN[:-1] + "3", "1234567890123"])
    def test_rejects_non_pan(self, digits):
        assert not luhn_ok(digits)

    @pytest.mark.parametrize("bad", ["", "4111", "abc", "4" * 25])
    def test_rejects_wrong_shape(self, bad):
        assert not luhn_ok(bad)


class TestFindPII:
    def test_detects_pan_contiguous_and_spaced(self):
        assert [h.kind for h in find_pii(f"card {PAN} ok")] == ["pan"]
        assert [h.kind for h in find_pii(f"card {PAN_SPACED} ok")] == ["pan"]

    def test_masked_card_is_not_a_pan(self):
        assert find_pii("card **** **** **** 4242") == []
        assert find_pii("card ending 4242") == []

    def test_luhn_gate_blocks_arbitrary_digit_runs(self):
        assert find_pii("order 1234567890123 shipped") == []

    def test_detects_ssn_with_and_without_separators(self):
        assert [h.kind for h in find_pii("id 123-45-6789")] == ["ssn"]
        assert [h.kind for h in find_pii("id 123 45 6789")] == ["ssn"]

    def test_detects_email_and_phone(self):
        kinds = {h.kind for h in find_pii("mail a.b@example.co.in or call 9876543210")}
        assert {"email", "phone"} <= kinds

    def test_spans_recover_the_matched_substring(self):
        text = f"prefix {PAN_SPACED} suffix"
        hit = find_pii(text)[0]
        assert text[hit.start : hit.end].replace(" ", "") == PAN


class TestDisfluencies:
    def test_spoken_digit_run_survives_hesitation(self):
        tokens = tokenize("four one one one umm one one one one eh one one one one")
        # 4 followed by eleven 1s: the hesitations are removed, the digits survive
        assert spoken_digit_runs(tokens) == ["4" + "1" * 11]
        assert not any(luhn_ok(r) for r in spoken_digit_runs(tokens))

    def test_full_pan_spelled_out_is_luhn_valid(self):
        inverse = {v: k for k, v in sorted(DIGIT_WORDS.items(), key=lambda kv: -len(kv[0]))}
        spoken = " ".join(inverse[d] for d in PAN)
        assert any(luhn_ok(r) for r in spoken_digit_runs(tokenize(spoken)))

    def test_runs_are_broken_by_real_words(self):
        tokens = tokenize("one two and three four")
        assert spoken_digit_runs(tokens) == ["12", "34"]

    def test_strip_keeps_word_boundaries(self):
        text = speaking_digits_text("umbrella um and er 123 45 6789")
        assert "umbrella" in text
        assert "  " not in text
        assert find_pii(text, kinds=("ssn",)) != []

    def test_strip_is_idempotent(self):
        once = strip_disfluencies(tokenize("uh this um is er fine"))
        assert strip_disfluencies(once) == once


class TestNormalize:
    def test_casefolds_and_collapses_punctuation(self):
        assert normalize("Hello,   WORLD!!") == "hello world"

    def test_expands_contractions(self):
        assert normalize("I can't go") == "i cannot go"

    def test_nfkc_folds_fullwidth(self):
        assert normalize("ＨＥＬＬＯ") == "hello"

    def test_strips_unicode_format_characters(self):
        # Zero-width space inside a PAN should not obstruct Luhn.
        pan_zws = "4111\u200b1111\u200b1111\u200b1111"
        assert luhn_ok(pan_zws.replace(" ", "").replace("\u200b", ""))
        # After normalize, the ZWS is gone.
        assert "\u200b" not in normalize(pan_zws)
        # Soft hyphen and word joiner also stripped.
        assert "\u00ad" not in normalize("12\u00ad34")
        assert "\u2060" not in normalize("ab\u2060cd")

    def test_rejects_non_string(self):
        with pytest.raises(TypeError):
            normalize(42)  # type: ignore[arg-type]

    def test_empty_and_whitespace(self):
        assert tokenize("") == []
        assert tokenize("   ") == []


class TestPhraseScore:
    def test_exact_sequence_scores_one(self):
        hay = tokenize("this call is being recorded today")
        assert phrase_score(hay, tokenize("is being recorded")) == 1.0

    def test_single_token_substitution_still_matches(self):
        hay = tokenize("this call is being recorded")
        assert phrase_score(hay, tokenize("is being record")) > 0.5

    def test_unrelated_text_scores_zero(self):
        assert phrase_score(tokenize("completely different words"), tokenize("legal action now")) == 0.0

    def test_levenshtein_cap_returns_sentinel(self):
        assert levenshtein(["a", "b", "c"], ["x", "y", "z"], 1) == 2
        with pytest.raises(ValueError):
            levenshtein(["a"], ["b"], -1)


class TestCandidateGate:
    """The O(1) pre-filter in tier 0 must never reject a phrase it would match."""

    @given(
        needle=st.lists(st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=5),
        filler=st.lists(st.sampled_from(["xray", "yankee", "zulu"]), max_size=4),
    )
    def test_gate_never_rejects_a_containing_window(self, needle, filler):
        """If the needle is present, the pre-filter must let it through.

        Soundness direction only: the gate is allowed to be conservative in the
        other direction (letting an impossible phrase through to the DP), and
        repeated words make the naive set-intersection version reject real
        matches, which is exactly the bug this test exists to pin down.
        """
        haystack = filler + needle + filler
        matcher = MatchSpec.from_raw({"phrase": " ".join(needle)}, "test")
        counts = Counter(haystack)
        overlap = sum(min(n, counts[tok]) for tok, n in matcher.token_counts)
        assert overlap >= matcher.min_overlap
        assert phrase_score(haystack, matcher.tokens) == 1.0

    @given(
        needle=st.lists(st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=5),
        haystack=st.lists(st.sampled_from(["xray", "yankee", "zulu", "alpha"]), max_size=8),
    )
    def test_scoring_implies_gate_bound(self, needle, haystack):
        matcher = MatchSpec.from_raw({"phrase": " ".join(needle)}, "test")
        counts = Counter(haystack)
        overlap = sum(min(n, counts[tok]) for tok, n in matcher.token_counts)
        if phrase_score(haystack, matcher.tokens) > 0.0:
            assert overlap >= matcher.min_overlap


class TestRedaction:
    def test_removes_digits_entirely(self):
        redacted = redact_pii(f"pay {PAN} now and id 123 45 6789")
        assert PAN not in redacted.replace(" ", "")
        assert "123" not in redacted
        assert "[REDACTED:PAN]" in redacted

    def test_idempotent(self):
        once = redact_pii(f"card {PAN_SPACED}")
        assert redact_pii(once) == once

    def test_leaves_clean_text_untouched(self):
        text = "your outstanding balance is two thousand rupees"
        assert redact_pii(text) == text

    def test_hesitations_do_not_hide_pii(self):
        # the production path strips disfluencies *before* matching
        text = speaking_digits_text("card 4111 1111 umm 1111 1111")
        assert find_pii(text, kinds=("pan",)) != []


def test_disfluency_set_has_no_discourse_markers():
    # "so"/"like" are excluded on purpose: deleting them can join numbers
    # across a sentence boundary and fabricate an SSN.
    assert "so" not in DISFLUENCIES
    assert "like" not in DISFLUENCIES
