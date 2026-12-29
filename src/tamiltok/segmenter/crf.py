"""Character CRF: segmentation as B/M tagging of code points, with hand-made features.

A linear-chain CRF scores a whole label sequence at once: a weight for every
(feature, label) pair plus a weight for every label-to-label transition (so
it learns, say, that B right after B is rare). Training finds the weights
that make the gold labels most probable; prediction picks the best sequence
with Viterbi. The features below are where knowledge of Tamil goes in.

Label i is about the gap before code point i: B means a morph starts at i.
So the features look at both sides of that gap: what the stem so far ends
with (left) and what the rest of the word starts with (right).
"""

from collections.abc import Sequence

import sklearn_crfsuite

from tamiltok.segmenter.base import PULLI, Segmenter, char_class, labels_from_pieces, pieces_from_labels

BOW, EOW = "<w>", "</w>"  # padding for positions before the start and after the end


def char_features(word: str, i: int) -> dict[str, str | float | bool]:
    n = len(word)

    def at(j: int) -> str:
        # The code point at j, or a padding symbol off either end of the word.
        return word[j] if 0 <= j < n else (BOW if j < 0 else EOW)

    f: dict[str, str | float | bool] = {
        # A constant feature: its weight is each label's base rate.
        "bias": 1.0,
        # The code point itself (க, ி, ், ...).
        "c": word[i],
        # Its kind: vowel, consonant, vsign, pulli, aytham, digit, other.
        "cls": char_class(word[i]),
    }
    for k in (1, 2, 3):
        # The single code points 1-3 before and after, each as its own feature.
        f[f"c-{k}"] = at(i - k)
        f[f"c+{k}"] = at(i + k)
    # The kinds of the neighbours: "vowel sign after a bare consonant" is the
    # pattern of a vowel-initial suffix such as ில் or ை.
    f["cls-1"] = char_class(at(i - 1)) if i > 0 else BOW
    f["cls+1"] = char_class(at(i + 1)) if i + 1 < n else EOW
    for k in (1, 2, 3, 4):
        # The substring of length k ending just before i: how the stem so far ends.
        # Marked with <w> when it reaches the start of the word.
        f[f"left{k}"] = word[max(0, i - k) : i] if i >= k else BOW + word[:i]
    for k in (1, 2, 3, 4, 5):
        # The substring of length k starting at i: does a known suffix (கள், க்கு,
        # ில்) start here? Marked with </w> when it runs to the end of the word.
        f[f"right{k}"] = word[i : i + k] if i + k <= n else word[i:] + EOW
    # Everything from i to the end, if short: the strongest suffix clue of all,
    # e.g. "ில்" or "களில்" seen as a whole.
    f["tail"] = word[i:] if n - i <= 8 else "<long>"
    # Distance from the end and from the start, capped at 10. Tamil stacks
    # morphemes at the end, so cuts cluster near it; the first letters are
    # almost always one stem.
    f["from_end"] = str(min(n - i, 10))
    f["from_start"] = str(min(i, 10))
    # Explicit flags for the two cases the guide names. A vowel sign at a
    # boundary is the surface case (வீடுக|ள|ில் is wrong, கள|ில் is right).
    f["vowel_sign"] = f["cls"] == "vsign"
    f["pulli"] = word[i] == PULLI  # a morph can never start here
    f["after_pulli"] = at(i - 1) == PULLI  # a consonant cluster such as க்க is a common start
    return f


def word_features(word: str) -> list[dict[str, str | float | bool]]:
    return [char_features(word, i) for i in range(len(word))]


class CRFSegmenter(Segmenter):
    name = "crf"

    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 200):
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",  # quasi-Newton optimisation of the log-likelihood
            c1=c1,  # L1 penalty: drops useless features
            c2=c2,  # L2 penalty: keeps weights small
            max_iterations=max_iterations,
            all_possible_transitions=True,  # also learn weights for transitions unseen in training
        )

    def fit(self, words: Sequence[str], pieces: Sequence[Sequence[str]]) -> "CRFSegmenter":
        self.crf.fit([word_features(w) for w in words], [labels_from_pieces(p) for p in pieces])
        return self

    def _segment(self, word: str) -> list[str]:
        labels = self.crf.predict_single(word_features(word))
        return pieces_from_labels(word, labels)
