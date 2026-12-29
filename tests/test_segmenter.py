import pytest

from tamiltok.gold import Row
from tamiltok.segmenter import NAMES, load, model_path
from tamiltok.segmenter.base import (
    char_class,
    labels_from_pieces,
    pieces_from_labels,
    repair,
)
from tamiltok.segmenter.scoring import score
from tamiltok.segmenter.suffix import SUFFIXES, SuffixSegmenter

# A toy gold train set. Pieces follow the surface convention of data/gold/README.md.
TOY = [
    ("வீடுகளில்", ["வீடு", "கள", "ில்"]),
    ("வீடுகள்", ["வீடு", "கள்"]),
    ("வீடு", ["வீடு"]),
    ("மரங்கள்", ["மரங்", "கள்"]),
    ("மரங்களை", ["மரங்", "கள", "ை"]),
    ("பள்ளிக்கு", ["பள்ளி", "க்கு"]),
    ("பள்ளிகளில்", ["பள்ளி", "கள", "ில்"]),
    ("நாடுகளின்", ["நாடு", "கள", "ின்"]),
    ("நாடு", ["நாடு"]),
    ("அவர்களுடைய", ["அவர்", "கள", "ுடைய"]),
    ("படிக்கிறான்", ["படி", "க்கிற", "ான்"]),
    ("தமிழ்", ["தமிழ்"]),
] * 3  # repeated so the neural model has a few batches

# Words to check join-back on: unseen words, pulli, vowel signs, ஃ, a single
# letter, digits, Latin, mixed scripts.
TRICKY = [
    "வீடுகளில்", "கொண்டு", "க்", "க", "அ", "ஃ", "எஃகு", "ஸ்ரீ", "க்ஷேத்திரம்",
    "௧௨௩", "2020", "Google", "கூகுள்Google", "மாவட்டத்திலிருந்து", "ஔவையார்",
]  # fmt: skip


def test_labels_match_the_guide_table():
    word = "வீடுகளில்"
    assert list(word) == ["வ", "ீ", "ட", "ு", "க", "ள", "ி", "ல", "்"]
    assert labels_from_pieces(["வீடு", "கள", "ில்"]) == list("BMMMBMBMM")


def test_labels_for_veedugal():
    assert labels_from_pieces(["வீடு", "கள்"]) == list("BMMMBMM")


def test_labels_round_trip():
    for word, pieces in TOY:
        assert pieces_from_labels(word, labels_from_pieces(pieces)) == pieces


def test_a_B_on_pulli_is_read_as_M():
    assert pieces_from_labels("கள்", list("BMB")) == ["கள்"]
    assert pieces_from_labels("கள்", list("MBM")) == ["க", "ள்"]  # first piece always starts at 0


def test_repair_glues_pulli_and_rejects_bad_pieces():
    assert repair("கள்", ["கள", "்"]) == ["கள்"]
    assert repair("கள்", ["", "கள்", ""]) == ["கள்"]
    with pytest.raises(AssertionError):
        repair("கள்", ["கள"])


def test_char_class():
    assert [char_class(c) for c in "கி்அஃ௧a"] == ["consonant", "vsign", "pulli", "vowel", "aytham", "digit", "other"]


def test_suffix_list_size_and_forms():
    assert 50 <= len(SUFFIXES) <= 70
    assert not any(s.startswith("்") for s, _ in SUFFIXES)


def test_suffix_segmenter_examples():
    seg = SuffixSegmenter()
    assert seg.segment("வீடுகளில்") == ["வீடு", "கள", "ில்"]
    assert seg.segment("வீடுகள்") == ["வீடு", "கள்"]
    assert seg.segment("பள்ளிக்கு") == ["பள்ளி", "க்கு"]
    assert seg.segment("அவர்களுடைய") == ["அவர்", "கள", "ுடைய"]
    assert seg.segment("தமிழ்") == ["தமிழ்"]
    assert seg.segment("கள்") == ["கள்"]  # the stem must keep 2 letters


# --- every segmenter --------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train every segmenter on the toy data, save it and load it back."""
    pytest.importorskip("morfessor")
    pytest.importorskip("sklearn_crfsuite")
    pytest.importorskip("torch")
    import morfessor.utils

    from tamiltok.segmenter import neural
    from tamiltok.segmenter.training import save, train

    morfessor.utils.show_progress_bar = False
    directory = tmp_path_factory.mktemp("segmenters")
    counts = {w: 10 for w, _ in TOY} | {"கடல்": 5, "கடல்களில்": 5, "நாடுகளை": 7, "மரத்தில்": 6}
    small = neural.Config(embedding_dim=16, hidden_dim=16, max_epochs=40, patience=40, silver_epochs=1)
    out = {}
    for name in NAMES:  # morfessor before bilstm-crf-silver, which uses it
        seg = train(name, TOY, counts, directory, morfessor_min_count=1, n_silver=10, log=lambda _: None,
                    neural_config=small)
        save(seg, name, directory)
        out[name] = (seg, load(name, directory))
    return out


@pytest.mark.parametrize("name", NAMES)
def test_pieces_join_back(trained, name):
    seg, _ = trained[name]
    for word in TRICKY + [w for w, _ in TOY]:
        pieces = seg.segment(word)
        assert "".join(pieces) == word, (name, word, pieces)
        assert all(pieces), (name, word, pieces)
        assert not any(p.startswith("்") for p in pieces), (name, word, pieces)
    assert seg.segment("") == []
    assert seg.segment("2020") == ["2020"]


@pytest.mark.parametrize("name", NAMES)
def test_saved_model_gives_same_output(trained, name):
    seg, loaded = trained[name]
    words = TRICKY + [w for w, _ in TOY]
    assert loaded.segment_many(words) == seg.segment_many(words)


def test_segment_many_equals_segment(trained):
    seg, _ = trained["bilstm-crf"]
    words = TRICKY + [w for w, _ in TOY]
    assert seg.segment_many(words) == [seg.segment(w) for w in words]


def test_crf_learns_its_training_words(trained):
    seg, _ = trained["crf"]
    for word, pieces in TOY:
        assert seg.segment(word) == pieces


def test_crf_features():
    from tamiltok.segmenter.crf import char_features

    f = char_features("வீடுகளில்", 6)  # ி, where ில் starts
    assert f["c"] == "ி" and f["cls"] == "vsign" and f["vowel_sign"] is True
    assert f["c-1"] == "ள" and f["cls-1"] == "consonant"
    assert f["right3"] == "ில்" and f["right4"] == "ில்</w>"
    assert f["left2"] == "கள" and f["tail"] == "ில்"
    assert f["from_end"] == "3"
    assert char_features("வீடு", 0)["left1"] == "<w>"
    assert char_features("கள்", 2)["pulli"] is True


def test_morfessor_atoms_keep_pulli():
    pytest.importorskip("morfessor")
    from tamiltok.segmenter.morfessor_model import to_atoms

    assert to_atoms("கள்") == ("க", "ள்")
    assert to_atoms("வீடுகளில்") == ("வ", "ீ", "ட", "ு", "க", "ள", "ி", "ல்")


def test_unknown_segmenter():
    with pytest.raises(KeyError):
        model_path("nope")
    with pytest.raises(FileNotFoundError):
        load("crf", "/nonexistent-dir")


def test_score():
    rows = [Row(word=w, surface="|".join(p), freq_band="mid", source="wiki") for w, p in TOY[:12]]
    result = score(SuffixSegmenter(), rows)
    assert result.words == 12 and result.not_reconstructed == 0
    assert 0 < result.boundaries.f1 <= 1
    assert set(result.f1_by_band) == {"mid"} and set(result.f1_by_source) == {"wiki"}
