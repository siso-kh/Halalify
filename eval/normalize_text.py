"""One text-normalisation rule set, so WER is comparable across languages (T1 step 1.6).

WER is a string comparison, so every difference the comparison should *not* count — a comma, a
capital, an Arabic diacritic that only marks case — has to be removed from both the reference and
the hypothesis before they are compared. That is all this module does, and it does it in one
place so the harness cannot end up normalising its two sides differently.

The rules, and why each one is here:

* **NFKC** first, so presentation forms and ligatures (`ﬁ`) collapse to ordinary characters.
* **Lowercase**, because "The" and "the" are the same word.
* **Arabic diacritics and tatweel removed**. Harakat mark case endings and are routinely omitted
  in writing, and tatweel is pure stretching; keeping them would inflate WER for a correct
  transcript. Quranic annotation marks (U+06D6..U+06ED) go too, for the same reason.
* **Alef and hamza carriers folded** (`أ إ آ ٱ` → `ا`, `ى` → `ي`, `ئ` → `ي`, `ؤ` → `و`). These are
  the same words spelled differently; `ة` is deliberately *kept*, because folding it to `ه`
  merges genuinely different words.
* **Punctuation becomes a space**, not nothing: `middle-class` must not turn into `middleclass`,
  which no ASR system would ever emit.
* **Digits mapped to ASCII** (Arabic-Indic `٠١٢` and Eastern `۰۱۲`), because a recogniser emits
  ASCII digits whatever the language.
* **Whitespace collapsed**, so line breaks and tabs cannot change the token count.

Nothing here guesses about acoustics; it is a pure function of the string, and it is idempotent.
"""

from __future__ import annotations

import string
import unicodedata

#: Arabic marks that carry no lexical identity for a comparison: harakat, Quranic annotation,
#: superscript alef, and the small high marks above.
_ARABIC_MARK_RANGES = (
    (0x0610, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06ED),
)
TATWEEL = "\u0640"

#: Letters that are the same word spelled differently, plus the tatweel that is pure stretching.
_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
    }
)

#: Arabic-Indic (U+0660..) and Eastern Arabic-Indic (U+06F0..) digits to ASCII.
_DIGITS = str.maketrans(
    {**{chr(0x0660 + digit): str(digit) for digit in range(10)},
     **{chr(0x06F0 + digit): str(digit) for digit in range(10)}}
)

_STRIP = str.maketrans("", "", "".join(
    chr(code) for low, high in _ARABIC_MARK_RANGES for code in range(low, high + 1)
) + TATWEEL)


def _is_word_character(character: str) -> bool:
    """Keep letters and numbers, in any script; everything else separates tokens."""
    return unicodedata.category(character)[0] in ("L", "N")


def normalize(text: str) -> str:
    """Return the comparison form of `text`: lowercased, unpunctuated, single-spaced."""
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects a string, got {type(text).__name__}")
    folded = unicodedata.normalize("NFKC", text).lower()
    folded = folded.translate(_STRIP).translate(_FOLD).translate(_DIGITS)
    kept = "".join(
        character if _is_word_character(character) else " " for character in folded
    )
    return " ".join(kept.split())


def tokens(text: str) -> list[str]:
    """The normalised tokens: what a word-error count iterates over."""
    normalised = normalize(text)
    return normalised.split(" ") if normalised else []


def is_empty(text: str) -> bool:
    """True when nothing would be left to compare — a transcript made only of marks."""
    return not normalize(text)


#: Exposed so a report can show exactly what it strips.
PUNCTUATION = string.punctuation
