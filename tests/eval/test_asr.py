"""T2 step 2.3: the WER arithmetic, checked by hand and against an independent implementation."""

from __future__ import annotations

import random

import jiwer
import pytest

from eval.asr import word_error_rate, wer_delta_points


def test_a_single_substitution_is_one_error_over_the_reference_length() -> None:
    result = word_error_rate("the cat sat down", "the dog sat down")
    assert (result.substitutions, result.deletions, result.insertions) == (1, 0, 0)
    assert result.rate == pytest.approx(0.25)


def test_dropped_words_are_deletions_not_substitutions() -> None:
    result = word_error_rate("the cat sat down", "the cat")
    assert (result.substitutions, result.deletions, result.insertions) == (0, 2, 0)
    assert result.rate == pytest.approx(0.5)
    assert result.correct == 2


def test_extra_words_are_insertions() -> None:
    result = word_error_rate("the cat", "the big grey cat")
    assert (result.substitutions, result.deletions, result.insertions) == (0, 0, 2)
    assert result.rate == pytest.approx(1.0)


def test_a_perfect_hypothesis_scores_zero() -> None:
    assert word_error_rate("Mister Quilter is the apostle", "mister quilter is the apostle").rate == 0.0


def test_normalisation_is_applied_to_both_sides() -> None:
    # Punctuation, case and Arabic diacritics must not count as recognition errors. A hyphen and
    # an apostrophe become word breaks (D-024), so the matching hypothesis spells them that way.
    assert word_error_rate("The middle-class, isn't it?", "the middle class isn t it").rate == 0.0
    assert word_error_rate("الْحَمْدُ لِلَّهِ", "الحمد لله").rate == 0.0


def test_an_empty_reference_is_an_error_not_a_zero() -> None:
    with pytest.raises(ValueError):
        word_error_rate("", "anything")


def test_delta_is_output_minus_input_in_points() -> None:
    reference = "one two three four five six seven eight nine ten"
    block = wer_delta_points(reference, reference, "one two three four five")
    assert block["wer_input"] == 0.0
    assert block["wer_output"] == pytest.approx(0.5)
    assert block["wer_delta_points"] == pytest.approx(50.0)


def test_delta_is_zero_for_identical_text() -> None:
    reference = "speech clarity is the first priority"
    block = wer_delta_points(reference, reference, reference)
    assert block["wer_delta_points"] == 0.0


def test_edit_distance_agrees_with_jiwer_on_random_token_sequences() -> None:
    """An independent implementation (jiwer) cross-checks the hand-written DP."""
    rng = random.Random(2026)
    vocabulary = ["a", "b", "c", "d", "e", "f"]
    for _ in range(200):
        reference = [rng.choice(vocabulary) for _ in range(rng.randint(1, 8))]
        hypothesis = [rng.choice(vocabulary) for _ in range(rng.randint(0, 8))]
        ours = word_error_rate(" ".join(reference), " ".join(hypothesis))
        theirs = jiwer.wer(" ".join(reference), " ".join(hypothesis))
        assert ours.rate == pytest.approx(theirs), (reference, hypothesis)
