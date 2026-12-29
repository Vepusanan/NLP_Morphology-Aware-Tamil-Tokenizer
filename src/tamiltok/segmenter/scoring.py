"""Score a segmenter against gold rows with metrics.boundary_prf.

Boundary P/R/F1 are micro-averaged over words, in code point positions, as
for tokenizers. Exact match is the share of words whose whole segmentation
equals gold.
"""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from tamiltok.gold import BANDS, Row
from tamiltok.metrics import BoundaryScores, boundary_prf, cut_positions
from tamiltok.segmenter.base import Segmenter


@dataclass
class Result:
    words: int
    exact_match: float
    boundaries: BoundaryScores
    f1_by_band: dict[str, float]
    f1_by_source: dict[str, float]
    not_reconstructed: int
    predictions: list[list[str]]


def score(segmenter: Segmenter, rows: Sequence[Row]) -> Result:
    predicted = segmenter.segment_many([r.word for r in rows])
    gold = [r.pieces for r in rows]
    pred_cuts = [cut_positions(p) for p in predicted]
    gold_cuts = [cut_positions(g) for g in gold]
    bad = sum("".join(p) != r.word for p, r in zip(predicted, rows))

    def f1_where(key) -> dict[str, float]:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups[key(r)].append(i)
        return {
            g: boundary_prf([pred_cuts[i] for i in idx], [gold_cuts[i] for i in idx]).f1
            for g, idx in sorted(groups.items())
        }

    exact = sum(p == g for p, g in zip(predicted, gold)) / len(rows) if rows else math.nan
    return Result(
        words=len(rows),
        exact_match=exact,
        boundaries=boundary_prf(pred_cuts, gold_cuts),
        f1_by_band={b: f for b, f in f1_where(lambda r: r.freq_band).items() if b in BANDS},
        f1_by_source=f1_where(lambda r: r.source or "?"),
        not_reconstructed=bad,
        predictions=predicted,
    )


def errors(rows: Sequence[Row], predictions: Sequence[Sequence[str]]) -> list[tuple[Row, list[str]]]:
    """The rows the segmenter got wrong, with its prediction."""
    return [(r, list(p)) for r, p in zip(rows, predictions) if list(p) != r.pieces]
