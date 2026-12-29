"""Tokenizers by name, so scripts can say `--tokenizer NAME`.

To add a tokenizer, write a function that returns an object with
`tokenize(word) -> list[str]` and decorate it with @register("name").
An object may also have a `vocab_size` attribute; evaluate.py records it.

Registered here:
- word, char, letter: need no training. They are reference points, not
  contenders: "word" never cuts (fertility 1.0) and "char" cuts everywhere
  (boundary recall 1.0), so any real tokenizer should land between them.
- bpe-8k ... wordpiece-32k: the nine baselines, loaded from models/baselines/
  (train them with scripts/train_baselines.py).
- ref-mbert, ref-xlmr, ref-indicbert2, ref-gpt4, ref-gpt4o: pretrained
  tokenizers, downloaded into models/reference/ on first use.
- morph-<segmenter>-<bpe|unigram>-<8k|16k|32k>: the morphology-aware
  tokenizers, from models/morph/ (scripts/train_morph.py). morph-none-* is
  the control with no segmentation. Add -oracle to use the gold segmentation
  for gold words instead of the segmenter (evaluation only).

Trained files live in models/ at the repo root, or in $TAMILTOK_MODELS if set.
"""

import os
import unicodedata
from collections.abc import Callable
from functools import partial
from pathlib import Path

from tamiltok.metrics import Tokenizer

_REGISTRY: dict[str, Callable[[], Tokenizer]] = {}

MODELS_DIR = Path(os.environ.get("TAMILTOK_MODELS", Path(__file__).resolve().parents[2] / "models"))


def register(name: str) -> Callable[[Callable[[], Tokenizer]], Callable[[], Tokenizer]]:
    def decorator(factory: Callable[[], Tokenizer]) -> Callable[[], Tokenizer]:
        if name in _REGISTRY:
            raise ValueError(f"tokenizer {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return decorator


def names() -> list[str]:
    return sorted(_REGISTRY)


def load(name: str) -> Tokenizer:
    if name not in _REGISTRY:
        raise KeyError(f"unknown tokenizer {name!r}; known: {', '.join(names())}")
    return _REGISTRY[name]()


class WordTokenizer:
    """Every word is one token."""

    def tokenize(self, word: str) -> list[str]:
        return [word]


class CharTokenizer:
    """Every code point is one token: வீடு -> வ ீ ட ு."""

    def tokenize(self, word: str) -> list[str]:
        return list(word)


class LetterTokenizer:
    """Every Tamil letter is one token: வீடு -> வீ டு.

    A letter is a base character plus the vowel signs and pulli (்) after it,
    which are combining marks in Unicode.
    """

    def tokenize(self, word: str) -> list[str]:
        letters: list[str] = []
        for ch in word:
            if letters and unicodedata.category(ch).startswith("M"):
                letters[-1] += ch
            else:
                letters.append(ch)
        return letters


register("word")(WordTokenizer)
register("char")(CharTokenizer)
register("letter")(LetterTokenizer)


def _baseline(algorithm: str, vocab_size: int) -> Tokenizer:
    from tamiltok.train_baselines import BaselineTokenizer, model_path

    return BaselineTokenizer(model_path(MODELS_DIR, algorithm, vocab_size))


def _hf_reference(name: str) -> Tokenizer:
    from tamiltok.reference import HF_REFERENCES, HFPretrainedTokenizer

    model_id, revision = HF_REFERENCES[name]
    return HFPretrainedTokenizer(model_id, revision, MODELS_DIR / "reference" / "hf")


def _tiktoken_reference(name: str) -> Tokenizer:
    from tamiltok.reference import TIKTOKEN_REFERENCES, TiktokenTokenizer

    return TiktokenTokenizer(TIKTOKEN_REFERENCES[name], MODELS_DIR / "reference" / "tiktoken")


GOLD_DIR = Path(__file__).resolve().parents[2] / "data" / "gold"


def _morph(segmenter_name: str, algorithm: str, vocab_size: int, oracle: bool = False) -> Tokenizer:
    from tamiltok.morph_tokenizer import MorphTokenizer, OracleSegmenter
    from tamiltok.train_morph import load_segmenter, model_name, model_path

    name = model_name(segmenter_name, algorithm, vocab_size)
    path = model_path(MODELS_DIR, segmenter_name, algorithm, vocab_size)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; train it with scripts/train_morph.py --segmenters {segmenter_name}")
    seg = load_segmenter(segmenter_name, MODELS_DIR / "segmenters")
    if oracle:
        # Gold words get their gold segmentation; for evaluation only, never for training.
        from tamiltok.gold import read_gold

        gold = {w: p for split in ("train", "dev", "test") if (f := GOLD_DIR / f"{split}.tsv").exists()
                for w, p in read_gold(f)}  # fmt: skip
        if not gold:
            raise FileNotFoundError(f"no gold files in {GOLD_DIR}; the oracle needs them")
        seg, name = OracleSegmenter(gold, seg), name + "-oracle"
    return MorphTokenizer.load(path, seg, name)


def _register_all() -> None:
    # Names are listed here, not imported, so that loading the registry stays fast.
    from tamiltok.train_baselines import ALGORITHMS, VOCAB_SIZES, model_name

    for algorithm in ALGORITHMS:
        for size in VOCAB_SIZES:
            register(model_name(algorithm, size))(partial(_baseline, algorithm, size))
    for name in ("ref-mbert", "ref-xlmr", "ref-indicbert2"):
        register(name)(partial(_hf_reference, name))
    for name in ("ref-gpt4", "ref-gpt4o"):
        register(name)(partial(_tiktoken_reference, name))

    from tamiltok.segmenter import NAMES as SEGMENTERS
    from tamiltok.train_morph import ALGORITHMS as MORPH_ALGORITHMS
    from tamiltok.train_morph import VOCAB_SIZES as MORPH_SIZES

    for seg in ("none", *SEGMENTERS):
        for algorithm in MORPH_ALGORITHMS:
            for size in MORPH_SIZES:
                base = f"morph-{seg}-{algorithm}-{size // 1000}k"
                register(base)(partial(_morph, seg, algorithm, size))
                register(base + "-oracle")(partial(_morph, seg, algorithm, size, True))


_register_all()
