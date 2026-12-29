import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tamiltok import registry  # noqa: E402
from tamiltok.downstream import corpus, results  # noqa: E402
from tamiltok.downstream.encoding import Specials, WordEncoder  # noqa: E402
from tamiltok.downstream.finetune import FinetuneConfig, encode_ner, finetune, score  # noqa: E402
from tamiltok.downstream.mlm import IGNORE, MLMCollator, PretrainConfig, pretrain  # noqa: E402
from tamiltok.downstream.tasks import Example, Task, subsample  # noqa: E402
from tamiltok.morph_tokenizer import MorphTokenizer  # noqa: E402
from tamiltok.segmenter.suffix import SuffixSegmenter  # noqa: E402
from tamiltok.train_morph import train_hf, write_pretokenized  # noqa: E402

CORPUS = [
    "வீடுகளில் குழந்தைகள் விளையாடுகின்றன.",
    "அவர்களுடைய வீடுகள் பெரியவை.",
    "பள்ளிக்கு குழந்தைகள் சென்றனர்.",
    "நாடுகளின் தலைநகரங்கள் பற்றி படித்தான்.",
    "தமிழ் மொழி 2,000 ஆண்டுகள் பழமையானது.",
    "கடல்களில் மீன்கள் வாழ்கின்றன.",
] * 10

TINY = dict(hidden_size=32, num_layers=1, num_heads=2, intermediate_size=64, max_length=32, batch_size=8,
            epochs=2, save_every=3, log_every=2, eval_sentences=10, fp16=False)  # fmt: skip


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """A toy morph-aware BPE tokenizer registered as 'toy-morph', and a corpus file."""
    d = tmp_path_factory.mktemp("down")
    text = d / "train.txt"
    text.write_text("\n".join(CORPUS) + "\n", encoding="utf-8")
    pre = write_pretokenized(text, d / "pre.txt", SuffixSegmenter(), log=lambda _: None)
    path = train_hf("bpe", 256 + 120, pre, d / "toy.json")
    registry.register("toy-morph")(lambda: MorphTokenizer.load(path, SuffixSegmenter(), "toy-morph"))
    return d, text


def test_encoder_specials_and_words(toy):
    enc = WordEncoder("toy-morph")
    assert enc.specials.mask == enc.vocab_size  # no mask token in the vocabulary: one id added
    assert enc.n_embeddings == enc.vocab_size + 1
    ids, word_index = enc.words(["வீடுகளில்", "குழந்தைகள்"])
    assert len(ids) == len(word_index) and word_index[0] == 0 and word_index[-1] == 1
    assert enc.sentence("வீடுகளில் குழந்தைகள்") == ids


def test_corpus_build_and_cache(toy):
    d, text = toy
    enc = WordEncoder("toy-morph")
    a = corpus.build(enc, text, 1.0, d / "enc", log=lambda _: None)
    assert len(a) == len(CORPUS)
    assert list(a.sentence(0)) == enc.sentence(CORPUS[0])
    msgs = []
    b = corpus.build(enc, text, 1.0, d / "enc", log=msgs.append)
    assert "reusing" in msgs[0] and np.array_equal(a.tokens, b.tokens)
    half = list(corpus.sample_lines(text, 0.5))
    assert half == list(corpus.sample_lines(text, 0.5)) and 0 < len(half) < len(CORPUS)


def test_collator_masks_like_bert(toy):
    enc = WordEncoder("toy-morph")
    col = MLMCollator(enc, max_length=64)
    sentences = [np.array(enc.sentence(s)) for s in CORPUS] * 20
    b = col(sentences, torch.Generator().manual_seed(0))
    ids, labels, att = b["input_ids"], b["labels"], b["attention_mask"]
    picked = labels != IGNORE
    special = torch.isin(labels, torch.tensor(sorted(enc.special_ids)))
    assert not special.any()  # [CLS], [SEP], [PAD] are never picked
    assert (picked.sum(1) >= 1).all()
    real = (att == 1).sum() - 2 * len(sentences)
    assert 0.12 < picked.sum() / real < 0.2
    masked = (ids == enc.specials.mask) & picked
    assert 0.7 < masked.sum() / picked.sum() < 0.9  # ~80% [MASK]
    unchanged = (ids == labels) & picked
    assert 0.05 < unchanged.sum() / picked.sum() < 0.2  # ~10% kept (plus random hits on the same id)
    again = col(sentences, torch.Generator().manual_seed(0))
    assert torch.equal(again["input_ids"], ids)  # same seed, same masks


def test_collator_truncates(toy):
    enc = WordEncoder("toy-morph")
    b = MLMCollator(enc, max_length=6)([np.arange(10, 30)], torch.Generator().manual_seed(1))
    assert b["input_ids"].shape == (1, 6)


class StubEncoder:
    specials = Specials(pad=0, cls=1, sep=2, mask=3, unk=4)

    def word(self, w):
        return {"அ": (10,), "ஆஇ": (11, 12), "ஈஉஊ": (13, 14, 15)}[w]


def test_ner_label_alignment():
    ex = Example(words=["அ", "ஆஇ", "ஈஉஊ"], tags=[0, 1, 2])
    e, cut = encode_ner(StubEncoder(), ex, max_length=32)
    assert e.ids == [1, 10, 11, 12, 13, 14, 15, 2]
    assert e.labels == [IGNORE, 0, 1, IGNORE, 2, IGNORE, IGNORE, IGNORE]
    assert e.first == [1, 2, 4] and cut == 0
    e, cut = encode_ner(StubEncoder(), ex, max_length=6)  # room for 4 tokens: the last word doesn't fit
    assert e.first == [1, 2, None] and cut == 1
    assert e.ids == [1, 10, 11, 12, 2]


def test_ner_score_is_entity_level():
    task = Task("ner", "ner", ["O", "B-PER", "I-PER"], {}, "")
    gold = [Example(words=["a", "b", "c"], tags=[1, 2, 0])]
    assert score(task, [[1, 2, 0]], gold)["entity_f1"] == 1.0
    assert score(task, [[1, 0, 0]], gold)["entity_f1"] == 0.0  # wrong span: no credit


def _weights(path: Path):
    from transformers import BertForMaskedLM

    return BertForMaskedLM.from_pretrained(path).state_dict()


def test_pretrain_resume_matches_uninterrupted(toy, tmp_path):
    d, text = toy
    enc = WordEncoder("toy-morph")
    data = corpus.build(enc, text, 1.0, d / "enc", log=lambda _: None)
    cfg = PretrainConfig(**TINY)
    quiet = lambda _: None  # noqa: E731
    assert pretrain(enc, data, data, cfg, tmp_path / "a", "cpu", log=quiet)
    assert not pretrain(enc, data, data, cfg, tmp_path / "b", "cpu", stop_after_steps=5, log=quiet)
    assert pretrain(enc, data, data, cfg, tmp_path / "b", "cpu", log=quiet)  # resumes at step 5
    a, b = _weights(tmp_path / "a" / "final"), _weights(tmp_path / "b" / "final")
    assert all(torch.allclose(a[k], b[k]) for k in a)
    with pytest.raises(SystemExit):  # same run name, different settings
        pretrain(enc, data, data, PretrainConfig(**TINY | {"learning_rate": 1e-3}), tmp_path / "a", "cpu", log=quiet)


@pytest.mark.parametrize("kind", ["classification", "ner"])
def test_finetune_end_to_end_and_resume(toy, tmp_path, kind):
    d, text = toy
    enc = WordEncoder("toy-morph")
    data = corpus.build(enc, text, 1.0, d / "enc", log=lambda _: None)
    run = tmp_path / "mlm"
    pretrain(enc, data, data, PretrainConfig(**TINY), run, "cpu", log=lambda _: None)
    if kind == "classification":
        exs = [Example(text=s, label=i % 2) for i, s in enumerate(CORPUS)]
        task = Task("news", kind, ["a", "b"], {"train": exs, "validation": exs[:12], "test": exs[:12]}, "")
    else:
        exs = [Example(words=s.split(), tags=[1] + [0] * (len(s.split()) - 1)) for s in CORPUS]
        task = Task("ner", kind, ["O", "B-PER", "I-PER"], {"train": exs, "validation": exs[:12], "test": exs[:12]}, "")
    cfg = FinetuneConfig(epochs=2, batch_size=8, max_length=32, fp16=False)
    out = finetune(task, enc, 1, cfg, tmp_path / "ft", run / "final", device="cpu", log=lambda _: None)
    assert 1 <= out["best_epoch"] <= 2 and len(out["history"]) == 2
    metric = "entity_f1" if kind == "ner" else "macro_f1"
    assert 0.0 <= out["test"][metric] <= 1.0
    again = finetune(task, enc, 1, cfg, tmp_path / "ft", run / "final", device="cpu", log=lambda _: None)
    assert again["history"] == out["history"]  # resumed from the finished checkpoint, nothing retrained


def test_subsample():
    exs = [Example(text=str(i)) for i in range(1000)]
    assert len(subsample(exs, 0.01)) == 10 and subsample(exs, 0.01) == subsample(exs, 0.01)
    assert len(subsample(exs[:20], 0.01)) == 8


def test_summary_marks_ties(tmp_path):
    p = tmp_path / "d.csv"
    for model, vals in {"bpe": [0.80, 0.82, 0.84], "morph": [0.81, 0.83, 0.85], "uni": [0.60, 0.61, 0.62]}.items():
        for seed, v in enumerate(vals):
            results.append(p, {"tokenizer": model, "model": model, "task": "news", "seed": seed,
                               "data_fraction": 1.0, "test_macro_f1": v})  # fmt: skip
    text = results.summarize(results.read(p))
    lines = {line.split(" | ")[0].strip("| "): line for line in text.splitlines() if line.startswith("| ")}
    assert "** best" in lines["morph"] and "* tied" in lines["bpe"] and "tied" not in lines["uni"]
    assert results.done(p, "bpe", "news", 1, 1.0) and not results.done(p, "bpe", "ner", 1, 1.0)
    assert math.isclose(float(lines["morph"].split(" | ")[2]), 0.83)
