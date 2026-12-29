import math
from collections import Counter

import pytest

from tamiltok.metrics import (
    boundary_prf,
    compression,
    count_words,
    cut_positions,
    fertility,
    multi_token_share,
    read_gold,
    reconstructs,
    words,
)
from tamiltok.registry import load

GOLD = {4}  # வீடு | கள்

# The four rows of the worked example for வீடுகள் (houses), exactly as in the guide.
TABLE = [
    # pieces,                  cuts,   precision,  recall, F1
    (["வீடு", "கள்"], {4}, 1.00, 1.00, 1.00),
    (["வீடு", "க", "ள்"], {4, 5}, 0.50, 1.00, 0.67),
    (["வீ", "டுக", "ள்"], {2, 5}, 0.00, 0.00, 0.00),
    (["வீடுகள்"], set(), math.nan, 0.00, 0.00),
]


def test_word_is_seven_codepoints():
    assert len("வீடுகள்") == 7
    assert cut_positions(["வீடு", "கள்"]) == GOLD


@pytest.mark.parametrize("pieces, cuts, p, r, f1", TABLE)
def test_worked_example_table(pieces, cuts, p, r, f1):
    assert "".join(pieces) == "வீடுகள்"
    assert cut_positions(pieces) == cuts
    scores = boundary_prf(cut_positions(pieces), GOLD)
    if math.isnan(p):
        assert math.isnan(scores.precision)
    else:
        assert scores.precision == pytest.approx(p)
    assert scores.recall == pytest.approx(r)
    assert scores.f1 == pytest.approx(f1, abs=0.005)


def test_row_two_exact_f1():
    # P = 1/2, R = 1/1, F1 = 2 * 0.5 * 1 / (0.5 + 1) = 1 / 1.5 = 2/3
    assert boundary_prf({4, 5}, {4}).f1 == pytest.approx(2 / 3)


def test_micro_average_pools_counts_over_words():
    # Word 1: 1 of 1 cut right. Word 2: 0 of 3 cuts right, 3 gold cuts.
    pred = [{4}, {1, 2, 3}]
    gold = [{4}, {5, 6, 7}]
    s = boundary_prf(pred, gold)
    assert (s.correct, s.predicted, s.gold) == (1, 4, 4)
    assert s.precision == pytest.approx(1 / 4)  # macro-averaging would give (1 + 0) / 2 = 0.5
    assert s.recall == pytest.approx(1 / 4)


def test_no_cuts_on_either_side_is_undefined():
    s = boundary_prf([set()], [set()])
    assert math.isnan(s.precision) and math.isnan(s.recall) and math.isnan(s.f1)


def test_boundary_prf_needs_matching_lengths():
    with pytest.raises(ValueError):
        boundary_prf([{1}], [{1}, {2}])


def test_sentencepiece_marker_is_stripped():
    assert cut_positions(["▁வீடு", "கள்"]) == {4}
    assert cut_positions(["▁", "வீடு", "கள்"]) == {4}  # a lone ▁ is not a cut
    assert reconstructs(["▁வீடு", "கள்"], "வீடுகள்")


def test_wordpiece_marker_is_stripped():
    assert cut_positions(["வீடு", "##கள்"]) == {4}


def test_byte_cuts_map_to_codepoints():
    word = "வீடுகள்"
    b = word.encode("utf-8")  # 21 bytes, 3 per code point
    assert cut_positions([b[:12], b[12:]]) == {4}
    assert reconstructs([b[:12], b[12:]], word)


def test_byte_cut_inside_a_codepoint_never_matches():
    b = "வீடுகள்".encode("utf-8")
    cuts = cut_positions([b[:13], b[13:]])  # 1 byte into code point 4
    assert cuts == {4 + 1 / 3}
    assert boundary_prf(cuts, GOLD).correct == 0


def test_mixed_piece_types_rejected():
    with pytest.raises(TypeError):
        cut_positions(["வீடு", b"x"])


def test_words_removes_punctuation_and_symbols():
    assert words("1999-ஆம் ஆண்டு, (வீடுகள்)! ₹500 50%") == ["1999", "ஆம்", "ஆண்டு", "வீடுகள்", "500", "50"]


def test_fertility_counts_every_occurrence():
    counts = Counter({"வீடுகள்": 3, "வீடு": 1})
    segmented = {"வீடுகள்": ["வீடு", "கள்"], "வீடு": ["வீடு"]}
    assert fertility(segmented, counts) == pytest.approx((2 * 3 + 1) / 4)
    assert multi_token_share(segmented, counts) == pytest.approx(3 / 4)
    assert fertility(segmented, {"வீடு": 1}) == 1.0  # a subset, e.g. rare words only
    assert math.isnan(fertility(segmented, {}))


def test_compression_tamil_is_three_bytes_per_codepoint():
    c = compression({"வீடுகள்": ["வீடு", "கள்"]}, {"வீடுகள்": 1})
    assert c.chars_per_token == pytest.approx(7 / 2)
    assert c.bytes_per_token == pytest.approx(21 / 2)


def test_count_words():
    assert count_words(["வீடு வீடு.", "கள்"]) == Counter({"வீடு": 2, "கள்": 1})


def test_reference_tokenizers():
    assert load("word").tokenize("வீடுகள்") == ["வீடுகள்"]
    assert len(load("char").tokenize("வீடுகள்")) == 7
    assert load("letter").tokenize("வீடுகள்") == ["வீ", "டு", "க", "ள்"]
    with pytest.raises(KeyError):
        load("nope")


def test_read_gold(tmp_path):
    p = tmp_path / "gold.tsv"
    decomposed_ko = "\u0b95\u0bc6\u0bbe"
    p.write_text(f"word\tsegmentation\n# comment\nவீடுகள்\tவீடு கள்\n{decomposed_ko}ண்டு\t{decomposed_ko}ண்டு\n", encoding="utf-8")
    assert read_gold(p) == [("வீடுகள்", ["வீடு", "கள்"]), ("கொண்டு", ["கொண்டு"])]


def test_read_gold_rejects_mismatch(tmp_path):
    p = tmp_path / "gold.tsv"
    p.write_text("வீடுகள்\tவீடு கல்\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        read_gold(p)
