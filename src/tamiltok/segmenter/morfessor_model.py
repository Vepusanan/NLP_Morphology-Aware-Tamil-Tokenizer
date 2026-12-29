"""Morfessor Baseline: unsupervised, or semi-supervised with gold train.

Morfessor reads a word list with counts and looks for the set of morphs that
describes the whole list most compactly (minimum description length): a
small lexicon of morphs plus a short encoding of every word as morphs.
Frequent endings like கள் and ில் pay for themselves because so many words
reuse them.

Words are given to Morfessor as tuples of atoms, not strings. An atom is one
code point, except that ் is glued to the consonant before it, so Morfessor
can't propose a morph that starts with ். Vowel signs stay separate atoms,
so ில் (a vowel-sign-initial morph) is still possible.

In semi-supervised mode, gold train segmentations are passed as annotations.
Morfessor then pays an extra cost for disagreeing with them, weighted by
annotated_weight (None: Morfessor's default, which balances the annotated
words against the whole corpus).
"""

import math
from collections.abc import Iterable, Mapping, Sequence

import morfessor

from tamiltok.segmenter.base import PULLI, Segmenter


def to_atoms(word: str) -> tuple[str, ...]:
    """"கள்" -> ("க", "ள்"): one atom per code point, with ் glued to its consonant."""
    atoms: list[str] = []
    for ch in word:
        if ch == PULLI and atoms:
            atoms[-1] += ch
        else:
            atoms.append(ch)
    return tuple(atoms)


def log_count(count: int) -> int:
    """Morfessor's 'log' dampening (its -d log option): frequent words don't swamp the lexicon."""
    return int(round(math.log(count + 1, 2)))


DAMPENING = {"none": None, "log": log_count, "ones": lambda count: 1}


class MorfessorSegmenter(Segmenter):
    def __init__(self, corpusweight: float = 1.0, annotated_weight: float | None = None):
        self.corpusweight = corpusweight
        self.annotated_weight = annotated_weight
        self.model: morfessor.BaselineModel | None = None
        self.semi_supervised = False

    @property
    def name(self) -> str:  # type: ignore[override]
        return "morfessor-semi" if self.semi_supervised else "morfessor"

    def fit(
        self,
        word_counts: Mapping[str, int] | Iterable[tuple[str, int]],
        annotations: Sequence[tuple[str, Sequence[str]]] = (),
        dampening: str = "log",
        finish_threshold: float = 0.005,
    ) -> "MorfessorSegmenter":
        """Train on (word, count) pairs. annotations: (word, gold pieces) pairs from gold train."""
        items = word_counts.items() if isinstance(word_counts, Mapping) else word_counts
        model = morfessor.BaselineModel(corpusweight=self.corpusweight)
        model.load_data(((count, to_atoms(w)) for w, count in items), count_modifier=DAMPENING[dampening])
        if annotations:
            gold: dict[tuple[str, ...], list[tuple[tuple[str, ...], ...]]] = {}
            for word, pieces in annotations:
                gold.setdefault(to_atoms(word), []).append(tuple(to_atoms(p) for p in pieces))
            model.set_annotations(gold, annotatedcorpusweight=self.annotated_weight)
            self.semi_supervised = True
        model.train_batch(algorithm="recursive", finish_threshold=finish_threshold)
        self.model = model
        return self

    def _segment(self, word: str) -> list[str]:
        if self.model is None:
            raise RuntimeError("call fit() first")
        constructions, _cost = self.model.viterbi_segment(to_atoms(word))
        return ["".join(c) for c in constructions]
