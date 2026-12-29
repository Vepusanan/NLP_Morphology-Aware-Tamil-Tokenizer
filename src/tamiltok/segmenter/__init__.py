"""Morphological segmenters: each takes a word and returns its surface morphs.

    from tamiltok import segmenter
    seg = segmenter.load("crf")          # after scripts/train_segmenters.py
    seg.segment("வீடுகளில்")             # ['வீடு', 'கள', 'ில்']

The segmenters, simplest first:

    suffix             strip a fixed list of ~55 suffixes (no training)
    morfessor          Morfessor Baseline on the corpus word list (unsupervised)
    morfessor-semi     the same, with gold train as annotations
    crf                character CRF with hand-made features, trained on gold train
    bilstm-crf         BiLSTM-CRF trained on gold train
    bilstm-crf-silver  the same, pretrained on Morfessor's output first

Heavy libraries (morfessor, sklearn-crfsuite, torch) are imported only when
the segmenter that needs them is used.
"""

from pathlib import Path

from tamiltok.segmenter.base import B, M, Segmenter, labels_from_pieces, pieces_from_labels  # noqa: F401

NAMES = ("suffix", "morfessor", "morfessor-semi", "crf", "bilstm-crf", "bilstm-crf-silver")


def models_dir() -> Path:
    from tamiltok.registry import MODELS_DIR

    return MODELS_DIR / "segmenters"


def model_path(name: str, directory: str | Path | None = None) -> Path | None:
    """Where a trained segmenter is saved; None for the suffix list, which needs no file."""
    if name not in NAMES:
        raise KeyError(f"unknown segmenter {name!r}; known: {', '.join(NAMES)}")
    if name == "suffix":
        return None
    ext = ".pt" if name.startswith("bilstm") else ".pkl"
    return Path(directory or models_dir()) / f"{name}{ext}"


def load(name: str, directory: str | Path | None = None) -> Segmenter:
    path = model_path(name, directory)
    if path is None:
        from tamiltok.segmenter.suffix import SuffixSegmenter

        return SuffixSegmenter()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python scripts/train_segmenters.py --only {name}")
    if name.startswith("bilstm"):
        from tamiltok.segmenter.neural import NeuralSegmenter

        return NeuralSegmenter.load(path)
    return Segmenter.load(path)
