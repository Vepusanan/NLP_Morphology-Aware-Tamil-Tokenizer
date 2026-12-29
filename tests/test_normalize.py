import unicodedata

import pytest

from tamiltok.normalize import normalize, tamil_ratio

KO_ONE = "\u0b95\u0bca"  # க + ொ (one codepoint)
KO_TWO = "\u0b95\u0bc6\u0bbe"  # க + ெ + ா (two codepoints for the vowel sign)


def test_ko_two_forms_become_equal():
    assert KO_ONE != KO_TWO
    assert normalize(KO_ONE) == normalize(KO_TWO) == KO_ONE


@pytest.mark.parametrize(
    "two, one",
    [
        ("\u0bc6\u0bbe", "\u0bca"),  # ொ
        ("\u0bc7\u0bbe", "\u0bcb"),  # ோ
        ("\u0bc6\u0bd7", "\u0bcc"),  # ௌ
    ],
)
def test_all_split_vowel_signs_compose(two, one):
    assert normalize("\u0b95" + two) == "\u0b95" + one


def test_composes_across_a_removed_joiner():
    assert normalize("\u0b95\u0bc6\u200d\u0bbe") == KO_ONE


def test_whole_word_two_forms_equal():
    word = "கொண்டு"
    decomposed = unicodedata.normalize("NFD", word)
    assert decomposed != word
    assert normalize(decomposed) == word


@pytest.mark.parametrize("ch", ["\u200c", "\u200d", "\u00ad", "\u200b", "\ufeff"])
def test_removes_invisible_characters(ch):
    assert normalize(f"தமி{ch}ழ்") == "தமிழ்"


def test_strips_html_and_decodes_entities():
    assert normalize("<p>தமிழ் <b>மொழி</b></p> &amp; இலக்கியம்") == "தமிழ் மொழி & இலக்கியம்"


def test_keeps_less_than_sign_in_text():
    assert normalize("3 < 5 மற்றும் 7 > 2") == "3 < 5 மற்றும் 7 > 2"


def test_removes_urls_and_emails():
    text = "பார்க்க https://ta.wikipedia.org/wiki/தமிழ் அல்லது www.example.com எழுது info@example.lk"
    assert normalize(text) == "பார்க்க அல்லது எழுது"


def test_collapses_spaces_but_keeps_line_breaks():
    assert normalize("  ஒன்று \t  இரண்டு \r\n\n\n  மூன்று  ") == "ஒன்று இரண்டு\nமூன்று"


def test_non_breaking_space_becomes_space():
    assert normalize("ஒன்று\u00a0இரண்டு") == "ஒன்று இரண்டு"


@pytest.mark.parametrize(
    "text",
    ["<p>கொ&amp;ண்டு</p>  x", "\u0b95\u0bc6\u0bbe\n\n  y", "a < b\n\u200d"],
)
def test_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once


def test_empty():
    assert normalize("") == ""


def test_tamil_ratio_all_tamil():
    assert tamil_ratio("தமிழ் மொழி") == 1.0


def test_tamil_ratio_ignores_digits_and_punctuation():
    assert tamil_ratio("தமிழ், 2024!") == 1.0


def test_tamil_ratio_counts_vowel_signs():
    # த ம ி ழ ் = 5 Tamil marks and letters; "ab" = 2 Latin letters.
    assert tamil_ratio("தமிழ் ab") == pytest.approx(5 / 7)


def test_tamil_ratio_english_and_empty():
    assert tamil_ratio("Home | About us") == 0.0
    assert tamil_ratio("123 ...") == 0.0
