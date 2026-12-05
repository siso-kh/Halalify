"""The normaliser decides what WER does and does not count, so each rule is pinned here."""

from __future__ import annotations

import pytest

from eval.normalize_text import is_empty, normalize, tokens


# -- English -----------------------------------------------------------------


def test_case_and_punctuation_are_removed() -> None:
    assert normalize("Hello, World!") == "hello world"


def test_hyphen_separates_words_rather_than_joining_them() -> None:
    assert normalize("middle-class") == "middle class"


def test_apostrophe_is_a_separator() -> None:
    assert normalize("don't stop") == "don t stop"


def test_whitespace_is_collapsed() -> None:
    assert normalize("  THE \t quick\n\nbrown   fox ") == "the quick brown fox"


def test_ligature_is_expanded() -> None:
    assert normalize("\ufb01ne") == "fine"


def test_accented_latin_letters_survive() -> None:
    # A letter is content; dropping the accent would merge two real words in other languages.
    assert normalize("café") == "café"


def test_digits_are_kept() -> None:
    assert normalize("chapter 1984") == "chapter 1984"


# -- Arabic ------------------------------------------------------------------


def test_arabic_diacritics_are_removed() -> None:
    assert normalize("الْحَمْدُ لِلَّهِ") == "الحمد لله"


def test_tatweel_is_removed() -> None:
    assert normalize("مـــرحبا") == "مرحبا"


def test_alef_forms_are_folded() -> None:
    # ة is kept (see the taa-marbuta test), so only the alef letters change here.
    assert normalize("أحمد إبراهيم آمنة") == "احمد ابراهيم امنة"


def test_alef_maqsura_becomes_ya() -> None:
    assert normalize("مصطفى") == "مصطفي"


def test_hamza_carriers_are_folded() -> None:
    assert normalize("شئ مؤمن") == "شي مومن"


def test_taa_marbuta_is_kept() -> None:
    # Folding ة to ه would merge distinct words, so it stays.
    assert normalize("مدرسة") == "مدرسة"


def test_arabic_indic_digits_become_ascii() -> None:
    assert normalize("١٢٣") == "123"
    assert normalize("۱۲۳") == "123"


def test_arabic_punctuation_separates_words() -> None:
    assert normalize("مرحبا، بالعالم!") == "مرحبا بالعالم"


def test_quranic_marks_are_removed() -> None:
    assert normalize("بِسْمِ ٱللَّهِ") == "بسم الله"


# -- shared behaviour --------------------------------------------------------


def test_empty_and_punctuation_only_give_empty() -> None:
    assert normalize("") == ""
    assert normalize("   \n\t ") == ""
    assert normalize("?!...,،؛") == ""


def test_marks_alone_give_empty() -> None:
    assert is_empty("\u064b\u0651\u0670")
    assert not is_empty("سلام")


def test_normalisation_is_idempotent() -> None:
    sample = "  The QUICK, brown Fox — ١٩٨٤!\tالْحَمْدُ  "
    once = normalize(sample)
    assert normalize(once) == once


def test_tokens_are_the_normalised_words() -> None:
    assert tokens("Hello, world! 42") == ["hello", "world", "42"]
    assert tokens("   ") == []


def test_mixed_scripts_in_one_string() -> None:
    assert normalize("Lecture 1: مقدمة") == "lecture 1 مقدمة"


def test_non_string_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="expects a string"):
        normalize(42)  # type: ignore[arg-type]
