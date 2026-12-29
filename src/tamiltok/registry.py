"""Tokenizers by name, so scripts can say `--tokenizer NAME`.

To add a tokenizer, write a function that returns an object with
`tokenize(word) -> list[str]` and decorate it with @register("name").
An object may also have a `vocab_size` attribute; evaluate.py records it.

The three tokenizers here need no training. They are reference points, not
contenders: "word" never cuts (fertility 1.0) and "char" cuts everywhere
(boundary recall 1.0), so any real tokenizer should land between them.
"""

import unicodedata
from collections.abc import Callable

from tamiltok.metrics import Tokenizer

_REGISTRY: dict[str, Callable[[], Tokenizer]] = {}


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
