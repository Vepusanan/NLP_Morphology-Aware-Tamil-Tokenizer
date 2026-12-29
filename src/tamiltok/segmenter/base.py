"""What every segmenter shares: the interface, B/M labels and the rule about pulli.

A segmenter takes one word and returns its surface morphs, pieces that join
back into exactly that word (the same convention as the gold set, see
data/gold/README.md):

    segment("வீடுகளில்") -> ["வீடு", "கள", "ில்"]

Positions are code points, as in metrics.py. As a tagging problem, every code
point gets B if a morph starts there and M if not:

    வ  ீ  ட  ு  க  ள  ி  ல  ்
    B  M  M  M  B  M  B  M  M

A morph can never start with ் (pulli): it belongs to the consonant before
it. Every segmenter goes through Segmenter.segment, which enforces that and
checks the pieces join back, so no implementation can break either rule.
"""

import pickle
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

PULLI = "\u0bcd"  # ்
B, M = "B", "M"


def char_class(ch: str) -> str:
    """The kind of Tamil character: vowel, consonant, vsign (vowel sign), pulli, aytham, digit or other."""
    o = ord(ch) if len(ch) == 1 else -1
    if 0x0B85 <= o <= 0x0B94:
        return "vowel"
    if 0x0B95 <= o <= 0x0BB9:
        return "consonant"
    if 0x0BBE <= o <= 0x0BCC or o == 0x0BD7:
        return "vsign"
    if o == 0x0BCD:
        return "pulli"
    if o == 0x0B83:
        return "aytham"  # ஃ
    if 0x0BE6 <= o <= 0x0BEF:
        return "digit"
    return "other"


def letter_count(text: str) -> int:
    """Number of written Tamil letters (a base letter plus its signs counts once)."""
    return sum(char_class(ch) in ("vowel", "consonant", "aytham") for ch in text)


def is_tamil(word: str) -> bool:
    return letter_count(word) > 0


def can_cut(word: str, i: int) -> bool:
    """Whether a morph may start at code point i: inside the word and not on a pulli."""
    return 0 < i < len(word) and word[i] != PULLI


def labels_from_pieces(pieces: Sequence[str]) -> list[str]:
    """["வீடு", "கள்"] -> B M M M B M M: B on the first code point of every piece."""
    labels = []
    for piece in pieces:
        labels += [B] + [M] * (len(piece) - 1)
    return labels


def pieces_from_labels(word: str, labels: Sequence[str]) -> list[str]:
    """The inverse of labels_from_pieces. A B where no cut is allowed is read as M."""
    if len(labels) != len(word):
        raise ValueError(f"{len(labels)} labels for a word of {len(word)} code points")
    cuts = [i for i, label in enumerate(labels) if label == B and can_cut(word, i)]
    return pieces_from_cuts(word, cuts)


def pieces_from_cuts(word: str, cuts: Sequence[int]) -> list[str]:
    bounds = [0, *sorted(set(cuts)), len(word)]
    return [word[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]


def repair(word: str, pieces: Sequence[str]) -> list[str]:
    """Drop empty pieces and glue a piece that starts with ் onto the one before.

    Raises if the pieces don't join back into the word: that is a bug in the
    segmenter, not something to paper over.
    """
    if "".join(pieces) != word:
        raise AssertionError(f"segmenter bug: {list(pieces)!r} does not join to {word!r}")
    out: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if out and piece[0] == PULLI:
            out[-1] += piece
        else:
            out.append(piece)
    return out


class Segmenter(ABC):
    """Subclasses implement _segment; callers use segment (or tokenize, the same thing)."""

    name = "segmenter"

    def segment(self, word: str) -> list[str]:
        if not word:
            return []
        if not is_tamil(word):
            return [word]  # numbers, Latin words: nothing to segment
        return repair(word, self._segment(word))

    def tokenize(self, word: str) -> list[str]:
        """So a segmenter can be passed anywhere metrics.py expects a tokenizer."""
        return self.segment(word)

    def segment_many(self, words: Sequence[str]) -> list[list[str]]:
        return [self.segment(w) for w in words]

    @abstractmethod
    def _segment(self, word: str) -> list[str]: ...

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "Segmenter":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} holds a {type(obj).__name__}, not a {cls.__name__}")
        return obj
