"""Train tiny tokenizers on a toy corpus to check settings and the shared interface."""

import pytest

from tamiltok.metrics import cut_positions, reconstructs
from tamiltok.train_baselines import (
    BaselineTokenizer,
    make_training_sample,
    model_name,
    train_sentencepiece,
    train_wordpiece,
)

pytest.importorskip("sentencepiece")
pytest.importorskip("tokenizers")

WORDS = "வீடு வீடுகள் வீடுகளில் மரம் மரங்கள் மரங்களில் பள்ளி பள்ளிக்கு பள்ளிகள் குழந்தை குழந்தைகள் குழந்தைகளுக்கு"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    path = tmp_path_factory.mktemp("corpus") / "train.txt"
    path.write_text("\n".join([WORDS] * 200 + ["abc 123 , ."]) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    return {
        "bpe": BaselineTokenizer(train_sentencepiece("bpe", 290, corpus, out / "bpe.model")),
        "unigram": BaselineTokenizer(train_sentencepiece("unigram", 290, corpus, out / "unigram.model")),
        "wordpiece": BaselineTokenizer(train_wordpiece(150, corpus, out / "wordpiece.json")),
    }


def test_model_name():
    assert model_name("bpe", 8000) == "bpe-8k"
    assert model_name("wordpiece", 32000) == "wordpiece-32k"


@pytest.mark.parametrize("algorithm", ["bpe", "unigram", "wordpiece"])
def test_pieces_rebuild_the_word(trained, algorithm):
    for word in WORDS.split():
        pieces = trained[algorithm].tokenize(word)
        assert reconstructs(pieces, word), (algorithm, word, pieces)


@pytest.mark.parametrize("algorithm", ["bpe", "unigram", "wordpiece"])
def test_vowel_signs_survive(trained, algorithm):
    # A wrong normalizer (NFD + strip accents) would delete ீ and ் without any error.
    pieces = trained[algorithm].tokenize("வீடுகள்")
    text = "".join(p.lstrip("▁").removeprefix("##") for p in pieces)
    assert "\u0bc0" in text and "\u0bcd" in text


def test_sentencepiece_byte_fallback_returns_bytes(trained):
    pieces = trained["bpe"].tokenize("வீடு௵")  # ௵ never appears in training
    assert all(isinstance(p, bytes) for p in pieces)
    assert reconstructs(pieces, "வீடு௵")
    assert 4 in cut_positions(pieces)


def test_wordpiece_has_bert_special_tokens(trained):
    assert trained["wordpiece"].tokenize("௵") == ["[UNK]"]  # WordPiece has no byte fallback


def test_vocab_size_reported(trained):
    assert trained["bpe"].vocab_size == 290


def test_missing_model_file_explains(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_baselines"):
        BaselineTokenizer(tmp_path / "nope.model")


def test_training_sample_is_fixed(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("".join(f"line {i}\n" for i in range(100)), encoding="utf-8")
    a = make_training_sample(src, tmp_path / "a.txt", 10).read_text(encoding="utf-8")
    b = make_training_sample(src, tmp_path / "b.txt", 10).read_text(encoding="utf-8")
    assert a == b and len(a.splitlines()) == 10
