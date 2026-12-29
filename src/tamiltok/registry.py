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


_register_all()
