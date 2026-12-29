import csv

import pytest

from tamiltok import analysis
from tamiltok.report import Parsed, latest_rows, line_figure, parse, series, summary_table


def test_parse_names():
    assert parse("bpe-16k") == Parsed("baseline", "bpe", 16000)
    assert parse("wordpiece-8k") == Parsed("baseline", "wordpiece", 8000)
    assert parse("morph-crf-unigram-32k") == Parsed("morph", "unigram", 32000, "crf")
    assert parse("morph-none-bpe-8k") == Parsed("control", "bpe", 8000, "none")
    assert parse("morph-bilstm-crf-silver-bpe-8k-oracle") == Parsed("oracle", "bpe", 8000, "bilstm-crf-silver")
    assert parse("ref-gpt4") is None and parse("letter") is None


def _write(path, rows):
    cols = ["date", "tokenizer", "test_set", "vocab_size", "fertility", "fertility_rare", "multi_token_share",
            "chars_per_token", "boundary_precision", "boundary_recall", "boundary_f1", "boundary_f1_rare"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def results(tmp_path):
    rows = []
    for name, fert in [("bpe-8k", 2.0), ("bpe-16k", 1.8), ("morph-crf-bpe-8k", 2.2), ("morph-crf-bpe-16k", 2.0),
                       ("ref-gpt4", 11.0), ("word", 1.0)]:
        rows.append({"date": "2026-01-01", "tokenizer": name, "test_set": "corpus_test", "fertility": fert,
                     "multi_token_share": 0.5})
    rows.append({"date": "2026-01-02", "tokenizer": "bpe-8k", "test_set": "corpus_test", "fertility": 1.9})  # rerun
    path = tmp_path / "intrinsic.csv"
    _write(path, rows)
    return path


def test_latest_row_wins(results):
    rows = latest_rows(results)
    assert rows[("bpe-8k", "corpus_test")]["fertility"] == "1.9"


def test_series_groups_lines(results):
    data = series(latest_rows(results), "corpus_test", "fertility")
    assert set(data) == {"bpe"}
    lines = {p.kind: pts for p, pts in data["bpe"].items()}
    assert lines["baseline"] == [(8000, 1.9), (16000, 1.8)]
    assert lines["morph"] == [(8000, 2.2), (16000, 2.0)]


def test_line_figure_writes_png(results, tmp_path):
    pytest.importorskip("matplotlib")
    out = line_figure(latest_rows(results), "corpus_test", "fertility", "tokens per word", "t", tmp_path / "f.png")
    assert out is not None and out.stat().st_size > 1000
    assert line_figure(latest_rows(results), "gold_test", "boundary_f1", "F1", "t", tmp_path / "g.png") is None


def test_summary_table(results):
    text = summary_table(latest_rows(results))
    lines = text.splitlines()
    assert lines[0] == "### corpus_test"
    order = [line.split(" | ")[0].lstrip("| ") for line in lines[3:] if line.startswith("| ")]  # data rows (the header is line 2)
    assert order[0] == "word" and order[-1] == "ref-gpt4"
    assert "| 50.0 |" in text  # pct_words_split is a percentage


class Fixed:
    def __init__(self, table):
        self.table = table

    def tokenize(self, word):
        return self.table[word]


def test_boundary_examples():
    gold = [("வீடுகள்", ["வீடு", "கள்"]), ("மரம்", ["மரம்"])]
    a = Fixed({"வீடுகள்": ["▁வீடு", "கள்"], "மரம்": ["▁மரம்"]})
    b = Fixed({"வீடுகள்": ["▁வீ", "டுகள்"], "மரம்": ["▁மரம்"]})
    rows = analysis.boundaries(a, b, gold)
    assert [r.word for r in rows] == ["வீடுகள்"]
    assert rows[0].score_a == 1.0 and rows[0].score_b == 0.0
    assert rows[0].a == "▁வீடு கள்"


def test_fertility_examples():
    a = Fixed({"x": ["x"], "y": ["y1", "y2", "y3"]})
    b = Fixed({"x": ["x"], "y": ["y"]})
    rows = analysis.fertility(a, b, {"x": 100, "y": 10})
    assert [(r.word, r.score_a, r.score_b, r.count) for r in rows] == [("y", 3, 1, 10)]


def test_show_bytes():
    assert analysis.show([b"\xe0\xae\x95", b"\xe0"]) == "க <e0>"
