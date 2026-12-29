"""Train any segmenter by name, on gold train and the corpus word counts.

Only gold train is used for training. Gold dev picks the winner and gold
test is scored once at the end, so neither may reach this module.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from tamiltok.gold import eligible
from tamiltok.segmenter import NAMES, Segmenter, load, model_path

Pairs = Sequence[tuple[str, Sequence[str]]]


def morfessor_words(word_counts: Mapping[str, int], min_count: int) -> list[tuple[str, int]]:
    """The corpus words Morfessor learns from: Tamil-only words seen at least min_count times."""
    return [(w, c) for w, c in word_counts.items() if c >= min_count and eligible(w)]


def silver_words(word_counts: Mapping[str, int], n: int, exclude: set[str]) -> list[str]:
    """The n most frequent eligible corpus words not in exclude, for silver labels."""
    out = []
    for w, _ in sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(out) >= n:
            break
        if w not in exclude and eligible(w):
            out.append(w)
    return out


def train(
    name: str,
    gold_train: Pairs,
    word_counts: Mapping[str, int] | None = None,
    models_dir: str | Path | None = None,
    morfessor_min_count: int = 5,
    n_silver: int = 50_000,
    log: Callable[[str], None] = print,
    neural_config=None,
) -> Segmenter:
    """Train the named segmenter and return it (unsaved).

    neural_config: a segmenter.neural.Config for the BiLSTM-CRF (default settings if None).
    """
    words = [w for w, _ in gold_train]
    pieces = [list(p) for _, p in gold_train]
    if name == "suffix":
        from tamiltok.segmenter.suffix import SuffixSegmenter

        return SuffixSegmenter()
    if name in ("morfessor", "morfessor-semi"):
        import morfessor.utils

        from tamiltok.segmenter.morfessor_model import MorfessorSegmenter

        morfessor.utils.show_progress_bar = False
        if word_counts is None:
            raise ValueError("Morfessor needs the corpus word counts")
        corpus = morfessor_words(word_counts, morfessor_min_count)
        log(f"  Morfessor: {len(corpus):,} word types seen at least {morfessor_min_count} times")
        annotations = list(zip(words, pieces)) if name == "morfessor-semi" else ()
        return MorfessorSegmenter().fit(corpus, annotations)
    if name == "crf":
        from tamiltok.segmenter.crf import CRFSegmenter

        return CRFSegmenter().fit(words, pieces)
    if name in ("bilstm-crf", "bilstm-crf-silver"):
        from tamiltok.segmenter.neural import NeuralSegmenter

        silver: list[tuple[str, list[str]]] = []
        if name == "bilstm-crf-silver":
            if word_counts is None:
                raise ValueError("silver labels need the corpus word counts")
            teacher = load("morfessor", models_dir)  # unsupervised, so silver never sees gold
            silver_list = silver_words(word_counts, n_silver, exclude=set(words))
            silver = list(zip(silver_list, teacher.segment_many(silver_list)))
            log(f"  silver: {len(silver):,} corpus words segmented by Morfessor")
        return NeuralSegmenter(neural_config, name=name).fit(words, pieces, silver=silver, log=log)
    raise KeyError(f"unknown segmenter {name!r}; known: {', '.join(NAMES)}")


def save(segmenter: Segmenter, name: str, models_dir: str | Path | None = None) -> Path | None:
    path = model_path(name, models_dir)
    if path is not None:
        segmenter.save(path)
    return path
