import random
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from tamiltok.metrics import cut_positions, reconstructs
from tamiltok.morph_tokenizer import BYTE_TOKENS, MorphTokenizer, NoSegmenter, OracleSegmenter
from tamiltok.segmenter.suffix import SuffixSegmenter
from tamiltok.train_morph import train_hf, write_pretokenized

ROOT = Path(__file__).resolve().parents[1]

CORPUS = [
    "வீடுகளில் குழந்தைகள் விளையாடுகின்றன.",
    "அவர்களுடைய வீடுகள் பெரியவை.",
    "மரங்களை வெட்டக் கூடாது!",
    "பள்ளிக்கு குழந்தைகள் சென்றனர்.",
    "நாடுகளின் தலைநகரங்கள் பற்றி படித்தான்.",
    "தமிழ் மொழி 2,000 ஆண்டுகள் பழமையானது.",
    "இந்தியாவில் 28 மாநிலங்கள் உள்ளன.",
    "Google நிறுவனம் (1998) தொடங்கப்பட்டது.",
    "அவர் வீட்டுக்கு வந்தார்; பிறகு சென்றார்.",
    "கடல்களில் மீன்கள் வாழ்கின்றன.",
    "பள்ளிகளில் மாணவர்கள் படிக்கிறார்கள்.",
    "ஊர்களுக்கு இடையே சாலைகள் உள்ளன.",
] * 20

WORDS = sorted({w.strip(".,;!()") for line in CORPUS for w in line.split()})
EXTRAS = ["2024", "3.14", "Python", "(", ")", "«", "»", "—", "😀", "ஸ்ரீ", "க்ஷ", "ஔ", "ஃ", "௧௨", "é", "中文"]


def random_sentences(n: int, seed: int = 0) -> list[str]:
    """Sentences mixing toy words with digits, Latin, punctuation, emoji, unseen characters and odd spacing."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        tokens = [rng.choice(WORDS + EXTRAS) for _ in range(rng.randint(1, 12))]
        text = ""
        for t in tokens:
            text += rng.choice([" ", " ", " ", "  ", ", ", "-", "\n"]) + t if text else t
        if i % 10 == 0:
            text = " " + text + " "  # leading and trailing spaces
        out.append(text + rng.choice(["", ".", "?", "!"]))
    return out


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("morph")
    train = d / "train.txt"
    train.write_text("\n".join(CORPUS) + "\n", encoding="utf-8")
    seg = SuffixSegmenter()
    corpus = write_pretokenized(train, d / "pre.txt", seg, log=lambda _: None)
    out = {}
    for algorithm in ("bpe", "unigram"):
        path = train_hf(algorithm, 256 + 150, corpus, d / f"{algorithm}.json")
        out[algorithm] = (MorphTokenizer.load(path, seg), path)
    return out


class FixedSegmenter(SuffixSegmenter):
    """The guide's segmentation, whatever the suffix list would do."""

    def _segment(self, word):
        return {"வீடுகளில்": ["வீடு", "கள", "ில்"], "குழந்தைகள்": ["குழந்தை", "கள்"]}.get(word, [word])


def test_pretokens_match_the_guide():
    morph = MorphTokenizer(Tokenizer.from_str(_empty_bpe()), FixedSegmenter())
    assert morph.pretokens("வீடுகளில் குழந்தைகள்") == ["▁வீடு", "கள", "ில்", "▁குழந்தை", "கள்"]


def test_pretokens_keep_every_space_and_split_punctuation():
    morph = MorphTokenizer(Tokenizer.from_str(_empty_bpe()), NoSegmenter())
    assert morph.pretokens("அவர், 2020 Google.") == ["▁அவர்", ",", "▁2020", "▁Google", "."]
    assert morph.pretokens("a  b") == ["▁a", "▁", "▁b"]
    assert morph.pretokens(" a ") == ["▁▁a", "▁"]
    assert morph.pretokens(" ") == ["▁▁"]
    assert morph.pretokens("") == []


@pytest.mark.parametrize("algorithm", ["bpe", "unigram"])
def test_hf_pre_tokenizer_equals_pretokens(trained, algorithm):
    morph, _ = trained[algorithm]
    for text in random_sentences(100, seed=1) + CORPUS[:12]:
        got = morph.hf.pre_tokenizer.pre_tokenize_str(text)
        assert [s for s, _ in got] == morph.pretokens(text), text
        for piece, (a, b) in got:  # offsets point back at the original text
            assert piece.replace("▁", " ").strip(" ") == text[a:b].strip(" ")


@pytest.mark.parametrize("algorithm", ["bpe", "unigram"])
def test_round_trip_on_100_sentences(trained, algorithm):
    morph, _ = trained[algorithm]
    sentences = random_sentences(100)
    assert len(sentences) == 100
    for text in sentences:
        assert morph.decode(morph.encode(text)) == text, repr(text)


@pytest.mark.parametrize("algorithm", ["bpe", "unigram"])
def test_round_trip_on_100_real_test_sentences(trained, algorithm):
    path = ROOT / "data/clean/test.txt"
    if not path.exists():
        pytest.skip("data/clean/test.txt not built")
    morph, _ = trained[algorithm]
    with path.open(encoding="utf-8") as f:
        sentences = [next(f).rstrip("\n") for _ in range(100)]
    for text in sentences:
        assert morph.decode(morph.encode(text)) == text, repr(text)


@pytest.mark.parametrize("algorithm", ["bpe", "unigram"])
def test_tokens_never_cross_a_morph_boundary(trained, algorithm):
    morph, _ = trained[algorithm]
    seg = SuffixSegmenter()
    for word in WORDS:
        pieces = morph.tokenize(word)
        assert reconstructs(pieces, word)
        assert cut_positions(seg.segment(word)) <= cut_positions(pieces), (word, pieces)


@pytest.mark.parametrize("algorithm", ["bpe", "unigram"])
def test_vocabulary(trained, algorithm):
    morph, path = trained[algorithm]
    vocab = Tokenizer.from_file(str(path)).get_vocab()
    assert all(b in vocab for b in BYTE_TOKENS)
    assert len(vocab) <= 256 + 150
    if algorithm == "bpe":
        assert "கள்" in vocab  # the plural is one token
        assert len(vocab) == 256 + 150 == morph.vocab_size
    # (On this toy corpus Unigram stops at ~90 pieces and spells கள் as கள + ்.)


def test_unseen_characters_fall_back_to_bytes(trained):
    morph, _ = trained["bpe"]
    pieces = morph.tokenize("中")
    assert pieces == [b"", b"\xe4", b"\xb8", b"\xad"]  # the ▁ token, then the three bytes of 中
    assert morph.tokenize("வீடுகள்")[0].startswith("▁")


def test_saved_file_reloads_the_same(trained, tmp_path):
    morph, _ = trained["bpe"]
    morph.save(tmp_path / "again.json")
    again = MorphTokenizer.load(tmp_path / "again.json", SuffixSegmenter())
    for text in random_sentences(20, seed=3):
        assert again.encode(text) == morph.encode(text)
    assert morph.decode(morph.encode("வீடுகளில்")) == "வீடுகளில்"  # still works after save


def test_oracle_uses_gold_first():
    oracle = OracleSegmenter({"வீடுகளில்": ["வீ", "டுகளில்"]}, SuffixSegmenter())
    assert oracle.segment("வீடுகளில்") == ["வீ", "டுகளில்"]
    assert oracle.segment("வீடுகள்") == ["வீடு", "கள்"]


def _empty_bpe() -> str:
    return Tokenizer(__import__("tokenizers").models.BPE()).to_str()
