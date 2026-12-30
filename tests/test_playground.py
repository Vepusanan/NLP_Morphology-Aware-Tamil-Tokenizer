"""The playground's logic (src/tamiltok/playground.py) and the Space builder, without trained models."""

import re
from pathlib import Path

import pytest

from tamiltok import playground, space
from tamiltok.playground import EXAMPLES, STATS_HEADERS, Chip, Playground, chips_for, lineup


class Fake:
    """Splits a word after its first code point; bytes if asked, like the byte-level tokenizers."""

    def __init__(self, as_bytes=False):
        self.as_bytes = as_bytes

    def tokenize(self, word):
        pieces = ["▁" + word[:1], word[1:]] if len(word) > 1 else ["▁" + word]
        return [p.encode("utf-8") for p in pieces] if self.as_bytes else pieces


@pytest.fixture
def pg(monkeypatch):
    def load(name):
        if name == "wordpiece-16k":
            raise FileNotFoundError("models/baselines/wordpiece-16k.json")
        return Fake(as_bytes=name.startswith("ref-"))

    monkeypatch.setattr(playground.registry, "load", load)
    return Playground("suffix", log=lambda *_: None)


def test_lineup_is_the_five_downstream_tokenizers():
    names = [n for _, n in lineup("crf")]
    assert names == ["bpe-16k", "unigram-16k", "wordpiece-16k", "morph-crf-bpe-16k", "morph-crf-unigram-16k"]


def test_six_examples_three_sri_lankan():
    assert len(EXAMPLES) == 6
    assert sum("Sri Lankan" in label for _, label in EXAMPLES) == 3


def test_chips_mark_word_start_and_bytes():
    assert chips_for(["▁வீடு", "கள்"]) == [Chip("வீடு", True), Chip("கள்", False)]
    assert chips_for([b"\xe0\xae\xb5", b""]) == [Chip("வ", True), Chip("▁", False)]
    half = chips_for([b"\xe0\xae", b"\xb5"])
    assert half[0] == Chip("E0 AE", True, is_byte=True) and half[1].is_byte


def test_analyse_rows_and_table(pg):
    page, table = pg.analyse("வீடுகளில்  குழந்தைகள்")
    assert "How to read this" in page
    assert "not available in this deployment" in page  # the missing WordPiece row, not a crash
    assert page.count("Morphemes (suffix segmenter)") == 1
    # 4 loaded tokenizers x 2 words x 2 pieces, plus the morpheme row (வீடு|கள|ில், குழந்த|ை|கள்)
    assert len(re.findall(r'class="tt-tok', page)) - 2 == 4 * 4 + 6  # minus the two legend samples
    assert [r[0] for r in table][-2:] == ["GPT-4o (o200k)", "GPT-4 (cl100k)"]
    assert all(len(r) == len(STATS_HEADERS) for r in table)
    assert table[0][1:3] == [4, 2.0]


def test_analyse_empty_and_escaping(pg):
    page, table = pg.analyse("   ")
    assert table == [] and "Type or paste" in page
    page, _ = pg.analyse("<b>x</b>")
    assert "<b>x</b>" not in page.replace("<b>How to read this:</b>", "")


def test_space_pins_and_model_list(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("gradio==6.34.0\nnumpy==2.4.6 ; python_full_version < '3.12'\n"
                   "numpy==2.6.0 ; python_full_version >= '3.12'\n", encoding="utf-8")  # fmt: skip
    assert space.pins(req, ["gradio", "numpy"]) == ["gradio==6.34.0", "numpy==2.4.6"]
    with pytest.raises(KeyError):
        space.pins(req, ["torch"])
    files = space.needed_models(Path("m"), "crf")
    targets = {str(p) for p in files.values()}
    assert {"morph/morph-crf-bpe-16k.json", "segmenters/crf.pkl", "baselines/bpe-16k.model"} <= targets
    assert not any("segmenters" in t for t in map(str, space.needed_models(Path("m"), "suffix").values()))


def test_space_build_refuses_missing_models(tmp_path):
    with pytest.raises(FileNotFoundError):
        space.build(tmp_path / "out", "suffix", models_dir=tmp_path / "nothing", log=lambda *_: None)


def test_space_requirements_per_segmenter(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("\n".join(f"{p}==1.0" for p in space.BASE + ["morfessor", "sklearn-crfsuite", "python-crfsuite",
                                                                 "scikit-learn", "torch"]) + "\n", encoding="utf-8")  # fmt: skip
    for name in space.SEGMENTERS:
        lines = space.requirements(name, req)
        has_torch = any(line.startswith("torch") for line in lines)
        assert has_torch == name.startswith("bilstm"), name
        if has_torch:
            assert "torch==1.0+cpu" in lines and lines[0].startswith("--extra-index-url https://download.pytorch.org")
    assert space.DEFAULT_SEGMENTER == "suffix"
    with pytest.raises(KeyError):
        space.needed_models(Path("m"), "no-such-segmenter")


def test_space_tiktoken_names_match_tiktoken():
    tiktoken_ext = pytest.importorskip("tiktoken_ext.openai_public")
    src = Path(tiktoken_ext.__file__).read_text(encoding="utf-8")
    for url, sha256 in space.TIKTOKEN_ENCODINGS.values():
        assert url in src and sha256 in src  # the URL and hash tiktoken itself checks
    names = {space.tiktoken_cache_name(u) for u, _ in space.TIKTOKEN_ENCODINGS.values()}
    assert names == {"9b5ad71b2ce5302211f9c61530b329a4922fc6a4", "fb374d419588a4632f3f557e76b4b70aebbca790"}


def test_space_check_flags_a_corrupt_tiktoken_file(tmp_path):
    url, _ = space.TIKTOKEN_ENCODINGS["cl100k_base"]
    bad = tmp_path / "reference" / "tiktoken" / space.tiktoken_cache_name(url)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not the encoding")
    plan = space.check("suffix", tmp_path)
    assert not plan.ok and plan.bad_hash == ["cl100k_base"]


def test_space_build_does_not_replace_a_foreign_folder(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    monkeypatch.setattr(space, "check", lambda *a, **k: space.Plan("suffix", {}, ["gradio==1"]))
    with pytest.raises(FileExistsError):
        space.build(out, "suffix", log=lambda *_: None)
    assert (out / "notes.txt").exists()
