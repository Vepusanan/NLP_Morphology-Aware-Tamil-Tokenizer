"""Tokenizer metrics: fertility, compression and boundary F1.

Every tokenizer is scored by this code, so the numbers are comparable. The only
thing a tokenizer must provide is `tokenize(word) -> list[str]` (or a list of
bytes, for byte-level tokenizers; see cut_positions).

All positions and lengths are in Unicode code points, not visible letters:
வீடுகள் is 7 code points (வ ீ ட ு க ள ்).
"""

import math
import sys
from bisect import bisect_right
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from tamiltok.normalize import normalize

# Markers some tokenizers put on pieces. SentencePiece starts a word with ▁;
# WordPiece (BERT) starts a non-initial piece with ##. Neither is part of the text.
PIECE_MARKERS = ("▁", "##")

# Bump this when words() changes, so cached word counts are rebuilt.
WORDS_VERSION = 1

# Punctuation (P*) and symbols (S*) become spaces before splitting into words.
_PUNCT_TO_SPACE = {
    cp: " " for cp in range(sys.maxunicode + 1) if unicodedata.category(chr(cp))[0] in "PS"
}

Piece = str | bytes
Cuts = set[float]  # cut positions; whole numbers unless a byte-level cut falls inside a code point


class Tokenizer(Protocol):
    def tokenize(self, word: str) -> list[Piece]: ...


# --- Words -------------------------------------------------------------------


def words(text: str) -> list[str]:
    """Split text into words: punctuation and symbols become spaces, then split on whitespace.

    "1999-ஆம் ஆண்டு," gives ["1999", "ஆம்", "ஆண்டு"]. Digits are kept.
    """
    return text.translate(_PUNCT_TO_SPACE).split()


def count_words(lines: Iterable[str]) -> Counter[str]:
    """Count how often each word occurs in some lines of text."""
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update(words(line))
    return counts


def segment_types(tokenizer: Tokenizer, word_counts: Mapping[str, int]) -> dict[str, list[Piece]]:
    """Tokenize each distinct word once. Same word, same pieces, so this is exact and fast."""
    return {w: tokenizer.tokenize(w) for w in word_counts}


# --- Fertility and compression -----------------------------------------------


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def fertility(segmented: Mapping[str, Sequence[Piece]], word_counts: Mapping[str, int]) -> float:
    """Average tokens per word: total tokens / total words, counting every occurrence.

    `segmented` maps each word to its pieces (from segment_types); `word_counts`
    says how often each word occurs. To get the fertility of rare words only,
    pass only the rare words in `word_counts`.
    """
    tokens = sum(len(segmented[w]) * n for w, n in word_counts.items())
    return _ratio(tokens, sum(word_counts.values()))


def multi_token_share(segmented: Mapping[str, Sequence[Piece]], word_counts: Mapping[str, int]) -> float:
    """Share of word occurrences split into two or more tokens."""
    split = sum(n for w, n in word_counts.items() if len(segmented[w]) >= 2)
    return _ratio(split, sum(word_counts.values()))


@dataclass(frozen=True)
class Compression:
    chars_per_token: float  # Unicode code points per token
    bytes_per_token: float  # UTF-8 bytes per token


def compression(segmented: Mapping[str, Sequence[Piece]], word_counts: Mapping[str, int]) -> Compression:
    """How much text each token carries. Higher is better.

    Counts the characters of the words themselves (spaces and punctuation are
    not counted), divided by the number of tokens.
    """
    tokens = sum(len(segmented[w]) * n for w, n in word_counts.items())
    chars = sum(len(w) * n for w, n in word_counts.items())
    nbytes = sum(len(w.encode("utf-8")) * n for w, n in word_counts.items())
    return Compression(_ratio(chars, tokens), _ratio(nbytes, tokens))


# --- Boundaries ----------------------------------------------------------------


def strip_marker(piece: str) -> str:
    for marker in PIECE_MARKERS:
        if piece.startswith(marker):
            return piece[len(marker) :]
    return piece


def cut_positions(pieces: Sequence[Piece]) -> Cuts:
    """Return the positions where a segmentation cuts inside its word, in code points.

    ["வீடு", "கள்"] gives {4}. A ▁ or ## marker is removed before counting, and
    a cut at the very start or end of the word is not a cut.

    Byte-level tokenizers should pass their pieces as bytes. Their cuts are
    mapped to code point positions. A cut inside a code point becomes a
    fraction (a cut after 1 of the 3 bytes of code point 4 is 4.33...), so it
    always counts as a wrong cut and can never match gold.
    """
    if not pieces:
        return set()
    if all(isinstance(p, bytes) for p in pieces):
        return _byte_cut_positions(pieces)  # type: ignore[arg-type]
    if not all(isinstance(p, str) for p in pieces):
        raise TypeError("pieces must be all str or all bytes")
    return _cuts_from_lengths([len(strip_marker(p)) for p in pieces])  # type: ignore[arg-type]


def _cuts_from_lengths(lengths: Iterable[float]) -> Cuts:
    cuts, pos = set(), 0.0
    for n in lengths:
        pos += n
        cuts.add(pos)
    return {c for c in cuts if 0 < c < pos}


def _byte_cut_positions(pieces: Sequence[bytes]) -> Cuts:
    text = b"".join(pieces).decode("utf-8")
    starts = []  # byte offset where each code point starts
    offset = 0
    for ch in text:
        starts.append(offset)
        offset += len(ch.encode("utf-8"))
    starts.append(offset)

    def to_codepoints(b: int) -> float:
        i = bisect_right(starts, b) - 1
        if starts[i] == b:
            return i
        return i + (b - starts[i]) / (starts[i + 1] - starts[i])

    byte_cuts = _cuts_from_lengths(len(p) for p in pieces)
    return {to_codepoints(int(b)) for b in byte_cuts}


def reconstructs(pieces: Sequence[Piece], word: str) -> bool:
    """True if the pieces, markers removed, join back into exactly the word."""
    if pieces and all(isinstance(p, bytes) for p in pieces):
        return b"".join(pieces) == word.encode("utf-8")  # type: ignore[arg-type]
    return "".join(strip_marker(p) for p in pieces) == word  # type: ignore[arg-type]


@dataclass(frozen=True)
class BoundaryScores:
    precision: float  # nan if the tokenizer made no cuts at all
    recall: float  # nan if gold has no cuts at all
    f1: float
    correct: int
    predicted: int
    gold: int


def boundary_prf(pred_cuts: Cuts | Sequence[Cuts], gold_cuts: Cuts | Sequence[Cuts]) -> BoundaryScores:
    """Boundary precision, recall and F1, micro-averaged over words.

    Pass one set of cuts per word, in the same order for prediction and gold
    (or a single set each, for one word). Correct, predicted and gold cuts are
    added up over all words first, and P, R and F1 computed once at the end,
    so long words with many cuts weigh more than short ones.

    Precision is undefined (nan) when no cuts were made; F1 is then 0 if gold
    had cuts. If neither side has any cut, F1 is nan too.
    """
    if isinstance(pred_cuts, (set, frozenset)):
        pred_cuts, gold_cuts = [pred_cuts], [gold_cuts]  # type: ignore[list-item]
    if len(pred_cuts) != len(gold_cuts):
        raise ValueError(f"{len(pred_cuts)} predicted words but {len(gold_cuts)} gold words")
    correct = sum(len(set(p) & set(g)) for p, g in zip(pred_cuts, gold_cuts))
    predicted = sum(len(p) for p in pred_cuts)
    gold = sum(len(g) for g in gold_cuts)
    precision, recall = _ratio(correct, predicted), _ratio(correct, gold)
    if predicted == 0 and gold == 0:
        f1 = math.nan
    elif correct == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return BoundaryScores(precision, recall, f1, correct, predicted, gold)


# --- Gold data -----------------------------------------------------------------


def read_gold(path: str | Path) -> list[tuple[str, list[str]]]:
    """Read a gold segmentation file: one word per line, `word<TAB>morph morph ...`.

    Morphemes are separated by single spaces and must join back into the word
    exactly (surface segmentation). Lines starting with # and blank lines are
    skipped, and so is a first line that reads `word<TAB>segmentation`. Both
    columns are normalized, so hand-typed text matches the corpus.
    """
    entries = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#") or (lineno == 1 and line.startswith("word\t")):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                raise ValueError(f"{path}:{lineno}: expected word<TAB>segmentation, got {line!r}")
            word = normalize(cols[0])
            morphemes = [normalize(m) for m in cols[1].split()]
            if "".join(morphemes) != word:
                raise ValueError(f"{path}:{lineno}: morphemes {morphemes} do not join into {word!r}")
            entries.append((word, morphemes))
    return entries
