import math
import random
from collections import Counter

import pytest

from tamiltok.gold import (
    Row,
    agreement,
    check_row,
    cohen_kappa,
    cut_candidates,
    eligible,
    frequency_bands,
    merge,
    read_gold,
    read_sheet,
    split_stratified,
    split_surface,
    write_sheet,
)
from tamiltok.metrics import cut_positions

# The three rows from the guide.
GUIDE = [
    ("வீடுகள்", "வீடு|கள்", "வீடு+கள்"),
    ("வீடுகளில்", "வீடு|கள|ில்", "வீடு+கள்+இல்"),
    ("படித்தார்கள்", "படி|த்த|ார்|கள்", "படி+த்த்+ஆர்+கள்"),
]


@pytest.mark.parametrize("word, surface, underlying", GUIDE)
def test_guide_rows_are_valid(word, surface, underlying):
    assert check_row(Row(word, surface, underlying)) == ([], [])


def test_veedugalil_cut_falls_inside_a_letter():
    # வ ீ ட ு | க ள | ி ல ்  -> cuts at 4 and 6; the second is between ள and its vowel sign ி
    assert cut_positions(split_surface("வீடு|கள|ில்")) == {4, 6}
    assert "வீடுகளில்"[6] == "\u0bbf"  # ி


def test_underlying_pieces_do_not_join():
    errors, _ = check_row(Row("வீடுகளில்", "வீடு|கள்|இல்"))
    assert errors and "join" in errors[0]


def test_spaces_around_bar_ignored():
    assert split_surface(" வீடு | கள் ") == ["வீடு", "கள்"]


def test_empty_piece_is_an_error():
    errors, _ = check_row(Row("வீடுகள்", "வீடு||கள்", "x"))
    assert errors and "empty piece" in errors[0]


def test_cut_before_pulli_is_an_error():
    errors, _ = check_row(Row("கள்", "கள|்", "x"))
    assert any("pulli" in e for e in errors)


def test_piece_without_tamil_letter_is_flagged():
    # "ி" alone is only a vowel sign
    errors, warnings = check_row(Row("கிளி", "க|ி|ளி", "x"))
    assert not errors
    assert any("no Tamil letter" in w for w in warnings)


def test_missing_underlying_is_a_warning():
    assert check_row(Row("வீடுகள்", "வீடு|கள்")) == ([], ["underlying column is empty"])


def test_unannotated_row_is_neither():
    assert check_row(Row("வீடுகள்")) == ([], [])


def test_decomposed_input_is_normalized(tmp_path):
    p = tmp_path / "s.tsv"
    ko = "\u0b95\u0bc6\u0bbe"  # கொ typed as two code points
    p.write_text(f"word\tsurface\n{ko}ண்டு\t{ko}ண்டு\n", encoding="utf-8")
    assert read_gold(p) == [("கொண்டு", ["கொண்டு"])]


def test_sheet_round_trip_and_read_gold(tmp_path):
    p = tmp_path / "s.tsv"
    write_sheet(p, [Row(w, s, u, "frequent", "wiki", "A") for w, s, u in GUIDE])
    rows = read_sheet(p)
    assert [r.word for r in rows] == [w for w, _, _ in GUIDE] and rows[0].annotator == "A"
    assert read_gold(p)[1] == ("வீடுகளில்", ["வீடு", "கள", "ில்"])


def test_read_gold_refuses_unfinished(tmp_path):
    p = tmp_path / "s.tsv"
    write_sheet(p, [Row("வீடுகள்")])
    with pytest.raises(ValueError, match="no surface"):
        read_gold(p)


def test_cut_candidates_skip_pulli():
    # வ ீ ட ு க ள ் : 6 gaps, the last is before ் so it is not a possible cut
    assert cut_candidates("வீடுகள்") == [1, 2, 3, 4, 5]


def test_cohen_kappa_known_values():
    assert cohen_kappa([True, False] * 5, [True, False] * 5) == 1.0
    # observed 0.5; both say yes half the time, so expected 0.5 -> kappa 0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    a = [True] * 20 + [False] * 30 + [True] * 5 + [False] * 45
    b = [True] * 20 + [False] * 30 + [False] * 5 + [True] * 0 + [False] * 45
    # 95 of 100 agree; A says yes 25%, B 20%: expected .25*.2 + .75*.8 = .65
    assert cohen_kappa(a, b) == pytest.approx((0.95 - 0.65) / (1 - 0.65))


def test_agreement_between_annotators():
    a = {"வீடுகளில்": ["வீடு", "கள", "ில்"], "வீடுகள்": ["வீடு", "கள்"]}
    b = {"வீடுகளில்": ["வீடு", "களில்"], "வீடுகள்": ["வீடு", "கள்"], "only_b": ["x"]}
    s = agreement("A", a, "B", b)
    assert s.words == 2 and s.exact == 0.5
    # A cuts {4, 6} and {4}; B cuts {4} and {4}: 2 shared of 3 and 2 -> F1 = 0.8
    assert s.f1 == pytest.approx(0.8)
    assert s.positions == 7 + 5
    assert 0 < s.kappa < 1


def test_merge_agreed_disagreed_and_adjudicated():
    rows = [
        Row("வீடுகள்", "வீடு|கள்", "u", annotator="A"),
        Row("வீடுகள்", "வீடு|கள்", "u", annotator="B"),
        Row("வீடுகளில்", "வீடு|கள|ில்", "u", annotator="A"),
        Row("வீடுகளில்", "வீடு|களில்", "u", annotator="B"),
        Row("மரங்கள்", "மரங்|கள்", "u", annotator="B"),
        Row("todo", "", annotator="A"),
    ]
    m = merge(rows, {})
    assert {r.word: r.annotator for r in m.rows} == {"வீடுகள்": "A+B", "மரங்கள்": "B"}
    assert m.unresolved == ["வீடுகளில்"]
    settled = merge(rows, {"வீடுகளில்": Row("வீடுகளில்", "வீடு|கள|ில்", "u")})
    assert not settled.unresolved
    assert {r.word: r.surface for r in settled.rows}["வீடுகளில்"] == "வீடு|கள|ில்"


def test_eligible():
    assert eligible("வீடுகள்")
    assert not eligible("ஆ")  # one letter
    assert not eligible("1999")
    assert not eligible("வீடுabc")
    assert not eligible("௧௨")  # Tamil digits


def test_frequency_bands():
    counts = Counter({"அஅ": 100, "இஇ": 50, "உஉ": 30, "எஎ": 10, "ஒஒ": 3, "ஓஓ": 1, "x": 999})
    bands = frequency_bands(counts)
    # eligible total 194, half is 97: அஅ alone reaches it
    assert bands == {"frequent": ["அஅ"], "mid": ["இஇ", "உஉ", "எஎ"], "rare": ["ஒஒ"]}


def test_split_stratified_balances_groups():
    keys = [("frequent", "wiki")] * 50 + [("rare", "wiki")] * 50
    out = split_stratified(keys, random.Random(0))
    for start in (0, 50):
        assert Counter(out[start : start + 50]) == {"train": 30, "dev": 10, "test": 10}


def test_nan_agreement_when_nothing_shared():
    assert math.isnan(agreement("A", {"x": ["x"]}, "B", {"y": ["y"]}).f1)
