"""Building the corpus: filtering documents, splitting sentences, train/dev/test splits."""

import hashlib
import random
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence

from tamiltok.normalize import normalize, tamil_ratio

MIN_TAMIL_RATIO = 0.7
MIN_WORDS = 3

# Sentence end: . ? or ! followed by whitespace. Splitting on every newline
# happens separately.
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
# A word this short before a full stop is probably an initial, as in
# "மு. கருணாநிதி" or "M. K. Stalin", not the end of a sentence:
# one Tamil letter (a consonant with or without a vowel sign) or one Latin capital,
# possibly after an opening bracket or quote, as in "(S. Durairaj)", or after
# another initial with no space, as in "அ.கா. பெருமாள்".
# Also English initials spelled in Tamil (எஸ். = S., எம். = M.) and common
# abbreviations (இரா. for names, பக். = page, மரு. = doctor); these were the
# most frequent three-codepoint words before a full stop in Tamil Wikipedia.
_ABBREVIATIONS = "எஸ் எம் ஆர் என் எல் எச் எசு ஒய் எப் எஃப் இரா பக் மரு".split()
_INITIAL = re.compile(
    r"(?:^|[\s(\[\"'‘“.])(?:[\u0B80-\u0BFF]{1,2}|[A-Z]|"
    + "|".join(_ABBREVIATIONS)
    + r")\.$"
)


def is_legacy_font_text(text: str, threshold: float = 0.2) -> bool:
    """Guess whether text is Tamil typed in an old font encoding (TSCII, TAM).

    Such text was stored as Latin-1 bytes, so it shows up as accented Latin
    letters like "¾Á¢Æ¢ø". Returns True if more than `threshold` of the letters
    fall in the Latin-1 range U+0080 to U+00FF.
    """
    letters = [ch for ch in text if unicodedata.category(ch)[0] in "LM"]
    if not letters:
        return False
    latin1 = sum(0x80 <= ord(ch) <= 0xFF for ch in letters)
    return latin1 / len(letters) > threshold


def split_sentences(text: str) -> list[str]:
    """Split text on newlines and on . ? ! followed by whitespace.

    Does not split after what looks like an initial (see _INITIAL).
    """
    sentences = []
    for line in text.split("\n"):
        current = ""
        for piece in _SENTENCE_END.split(line):
            current = f"{current} {piece}" if current else piece
            if not _INITIAL.search(current):
                sentences.append(current)
                current = ""
        if current:
            sentences.append(current)
    return [s.strip() for s in sentences if s.strip()]


def clean_document(
    text: str, min_ratio: float = MIN_TAMIL_RATIO, min_words: int = MIN_WORDS
) -> list[str]:
    """Turn one raw document into a list of clean Tamil sentences.

    Drops the whole document if it looks like a legacy font encoding. Then
    normalizes, splits into sentences, and keeps sentences that are mostly
    Tamil and have at least `min_words` words. Short lines are mostly
    headings and list items.
    """
    if is_legacy_font_text(text):
        return []
    return [
        s
        for s in split_sentences(normalize(text))
        if len(s.split()) >= min_words and tamil_ratio(s) > min_ratio
    ]


def split_ids(
    ids: Sequence[str], seed: int = 42, dev: float = 0.05, test: float = 0.05
) -> dict[str, list[str]]:
    """Assign document ids to train, dev and test with a fixed random seed.

    The ids are sorted first, so the result does not depend on the order the
    documents arrived in.
    """
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    n_dev, n_test = round(len(shuffled) * dev), round(len(shuffled) * test)
    return {
        "test": sorted(shuffled[:n_test]),
        "dev": sorted(shuffled[n_test : n_test + n_dev]),
        "train": sorted(shuffled[n_test + n_dev :]),
    }


class Deduplicator:
    """Drop sentences already seen, across every split.

    Process test first, then dev, then train: a sentence that also appears in
    test is then dropped from train, so it cannot leak test text into training.
    Stores 16-byte hashes, not the sentences, to keep memory small.
    """

    def __init__(self) -> None:
        self._seen: set[bytes] = set()
        self.dropped = 0

    def filter(self, sentences: Iterable[str]) -> Iterator[str]:
        for s in sentences:
            key = hashlib.blake2b(s.encode("utf-8"), digest_size=16).digest()
            if key in self._seen:
                self.dropped += 1
            else:
                self._seen.add(key)
                yield s
