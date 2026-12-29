from tamiltok.corpus import (
    Deduplicator,
    clean_document,
    is_legacy_font_text,
    split_ids,
    split_sentences,
)


def test_split_sentences_on_punctuation_and_newlines():
    text = "இது முதல் வாக்கியம். இது இரண்டா? ஆம்!\nபுதிய வரி"
    assert split_sentences(text) == [
        "இது முதல் வாக்கியம்.",
        "இது இரண்டா?",
        "ஆம்!",
        "புதிய வரி",
    ]


def test_split_sentences_keeps_initials_and_decimals():
    text = "மு. கருணாநிதி ஒரு தலைவர். M. K. Stalin பேசினார். விலை 3.5 ரூபாய்."
    assert split_sentences(text) == [
        "மு. கருணாநிதி ஒரு தலைவர்.",
        "M. K. Stalin பேசினார்.",
        "விலை 3.5 ரூபாய்.",
    ]


def test_split_sentences_keeps_initial_inside_brackets():
    text = "எஸ். துரைராஜ் (S. Durairaj) இந்திய அரசியல்வாதி ஆவார். அவர் பேசினார்."
    assert split_sentences(text) == [
        "எஸ். துரைராஜ் (S. Durairaj) இந்திய அரசியல்வாதி ஆவார்.",
        "அவர் பேசினார்.",
    ]


def test_split_sentences_keeps_spelled_and_joined_initials():
    text = "எம். ஜி. ஆர். நடித்தார். கதையை அ.கா. பெருமாள் எழுதினார்."
    assert split_sentences(text) == ["எம். ஜி. ஆர். நடித்தார்.", "கதையை அ.கா. பெருமாள் எழுதினார்."]


def test_legacy_font_text_detected():
    assert is_legacy_font_text("¾Á¢Æ¢ø ±ØÐõ ÅÆ¢¸û")
    assert not is_legacy_font_text("தமிழ் மொழி café")


def test_clean_document_filters_short_and_non_tamil():
    doc = "<p>வரலாறு</p>\nThis line is in English only.\nதமிழ் ஒரு பழமையான மொழி ஆகும்."
    assert clean_document(doc) == ["தமிழ் ஒரு பழமையான மொழி ஆகும்."]


def test_clean_document_drops_legacy_font():
    assert clean_document("¾Á¢Æ¢ø ±ØÐõ ÅÆ¢¸û ÁüÚõ") == []


def test_split_ids_is_deterministic_and_complete():
    ids = [str(i) for i in range(1000)]
    a = split_ids(ids, seed=42)
    b = split_ids(list(reversed(ids)), seed=42)
    assert a == b
    assert (len(a["train"]), len(a["dev"]), len(a["test"])) == (900, 50, 50)
    assert sorted(a["train"] + a["dev"] + a["test"]) == sorted(ids)
    assert split_ids(ids, seed=7) != a


def test_deduplicator_across_splits():
    dedup = Deduplicator()
    test = list(dedup.filter(["அ ஆ இ", "ஈ உ ஊ"]))
    train = list(dedup.filter(["அ ஆ இ", "எ ஏ ஐ", "எ ஏ ஐ"]))
    assert test == ["அ ஆ இ", "ஈ உ ஊ"]
    assert train == ["எ ஏ ஐ"]
    assert dedup.dropped == 2
