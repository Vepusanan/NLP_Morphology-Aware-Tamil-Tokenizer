"""Find real words that show how two tokenizers differ, to explain the numbers.

Two kinds of contrast:
- boundaries(): gold words where one tokenizer's cuts match gold and the
  other's don't, ranked by the difference in per-word boundary F1.
- fertility(): frequent corpus words where the two use the most different
  number of tokens, ranked by (token difference) x (word count), i.e. by how
  much each word moves the fertility gap.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tamiltok.metrics import Piece, Tokenizer, boundary_prf, cut_positions


def show(pieces: Sequence[Piece]) -> str:
    """Pieces as one readable string: "▁வீடு கள்"; bytes pieces as <xx>."""
    out = []
    for p in pieces:
        out.append(p if isinstance(p, str) else (p.decode("utf-8", "replace") if len(p) > 1 else f"<{p.hex()}>"))
    return " ".join(out)


def word_f1(pieces: Sequence[Piece], gold: Sequence[str]) -> float:
    """Boundary F1 of one word; 1.0 if neither side cuts (agreeing on 'no cut' is right)."""
    f1 = boundary_prf(cut_positions(pieces), cut_positions(gold)).f1
    return 1.0 if math.isnan(f1) else f1


@dataclass
class Example:
    word: str
    gold: str
    a: str
    b: str
    score_a: float
    score_b: float
    count: int = 0


def boundaries(a: Tokenizer, b: Tokenizer, gold: Sequence[tuple[str, Sequence[str]]], n: int = 20) -> list[Example]:
    """Gold words where a and b differ most in boundary F1 (a better first, then b better at the end)."""
    rows = []
    for word, pieces in gold:
        pa, pb = a.tokenize(word), b.tokenize(word)
        rows.append(Example(word, "|".join(pieces), show(pa), show(pb), word_f1(pa, pieces), word_f1(pb, pieces)))
    rows = [r for r in rows if r.score_a != r.score_b]
    rows.sort(key=lambda r: (r.score_b - r.score_a, r.word))
    return rows[:n] + [r for r in rows[-n:][::-1] if r not in rows[:n]]


def fertility(a: Tokenizer, b: Tokenizer, counts: Mapping[str, int], n: int = 20, top: int = 20000) -> list[Example]:
    """Among the `top` most frequent words, those whose token counts differ most, weighted by frequency."""
    rows = []
    for word, count in sorted(counts.items(), key=lambda kv: -kv[1])[:top]:
        pa, pb = a.tokenize(word), b.tokenize(word)
        if len(pa) != len(pb):
            rows.append(Example(word, "", show(pa), show(pb), len(pa), len(pb), count))
    rows.sort(key=lambda r: (-(r.score_a - r.score_b) * r.count, r.word))
    return rows[:n]
