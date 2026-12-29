"""Train the morphology-aware tokenizers: segment the corpus, then HF BPE or Unigram on the morphs.

Steps, for one segmenter:
1. Segment every distinct Tamil run in train_tokenizer.txt once (batched, cached).
2. Write the pre-tokenized corpus: each line's pre-tokens joined by spaces
   (data/clean/pretokenized/<segmenter>.txt).
3. Train BPE and Unigram on it at 8k/16k/32k with a plain whitespace
   pre-tokenizer, so each morph is one pre-token and nothing merges across.
4. Add the 256 byte tokens and save to models/morph/<name>.json.

The vocabulary sizes count everything, as in SentencePiece: 4 special tokens,
256 byte tokens and the learned pieces add up to exactly 8,000 (16,000, 32,000).
"""

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from tamiltok.morph_tokenizer import (
    _RUNS,
    _TAMIL_RUN,
    BYTE_TOKENS,
    SPECIAL_TOKENS,
    MorphTokenizer,
    NoSegmenter,
    add_byte_tokens,
    pretokenized_lines,
    save_model,
)
from tamiltok.segmenter.base import Segmenter
from tamiltok.train_baselines import VOCAB_SIZES as BASELINE_SIZES

ALGORITHMS = ("bpe", "unigram")
VOCAB_SIZES = BASELINE_SIZES  # the same sizes as the baselines, by rule


def model_name(segmenter: str, algorithm: str, vocab_size: int) -> str:
    """("crf", "bpe", 8000) -> "morph-crf-bpe-8k"."""
    return f"morph-{segmenter}-{algorithm}-{vocab_size // 1000}k"


def model_path(models_dir: str | Path, segmenter: str, algorithm: str, vocab_size: int) -> Path:
    return Path(models_dir) / "morph" / f"{model_name(segmenter, algorithm, vocab_size)}.json"


def load_segmenter(name: str, directory: str | Path | None = None) -> Segmenter:
    if name == "none":
        return NoSegmenter()
    from tamiltok import segmenter

    return segmenter.load(name, directory)


def tamil_runs(lines: Iterable[str]) -> set[str]:
    """Every distinct Tamil-block run in the text, the units the segmenter sees."""
    runs: set[str] = set()
    for line in lines:
        for word in line.split():
            runs.update(m.group() for m in _RUNS.finditer(word) if _TAMIL_RUN.match(m.group()))
    return runs


def write_pretokenized(train_file: Path, out: Path, segmenter: Segmenter, log=print) -> Path:
    """Segment the corpus once and write it as pre-tokens. Returns out."""
    morph = MorphTokenizer(Tokenizer(models.BPE()), segmenter)  # only its pre-tokenizing is used
    with train_file.open(encoding="utf-8") as f:
        runs = tamil_runs(f)
    log(f"  segmenting {len(runs):,} distinct Tamil words with {segmenter.name}...")
    morph.prime(runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with train_file.open(encoding="utf-8") as f, tmp.open("w", encoding="utf-8", newline="\n") as w:
        for line in pretokenized_lines(f, morph.pretokens):
            w.write(line + "\n")
    tmp.replace(out)
    return out


def train_hf(algorithm: str, vocab_size: int, pretokenized: Path, out: Path) -> Path:
    """Train HF BPE or Unigram on a pre-tokenized corpus and save it with byte tokens added."""
    learned = vocab_size - len(BYTE_TOKENS)  # the trainer's budget includes the special tokens
    if algorithm == "bpe":
        tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
        trainer = trainers.BpeTrainer(
            vocab_size=learned,
            min_frequency=0,  # as the baselines: the vocabulary size alone decides
            special_tokens=SPECIAL_TOKENS,
            show_progress=False,
            # limit_alphabet unset: every character in the corpus joins the alphabet,
            # like SentencePiece's character_coverage=1.0 in the baselines.
        )
    elif algorithm == "unigram":
        tok = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer(
            vocab_size=learned,
            special_tokens=SPECIAL_TOKENS,
            unk_token="<unk>",
            max_piece_length=16,  # same as max_sentencepiece_length in the baselines
            show_progress=False,
        )
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}; use one of {ALGORITHMS}")
    # The corpus is already cut into pre-tokens separated by spaces: split there and nowhere else.
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.train([str(pretokenized)], trainer)
    tok = add_byte_tokens(tok)
    save_model(tok, out)
    return out


def stamp(train_file: Path, segmenter_name: str, segmenters_dir: str | Path | None) -> str:
    """What the pre-tokenized corpus was built from, so a changed input forces a rebuild."""
    st = train_file.stat()
    parts = [f"source={train_file.name} size={st.st_size} mtime_ns={st.st_mtime_ns} segmenter={segmenter_name}"]
    if segmenter_name == "suffix":
        parts.append(f"suffixes={_suffix_list_hash()}")
    elif segmenter_name != "none":
        from tamiltok import segmenter

        path = segmenter.model_path(segmenter_name, segmenters_dir)
        if path is not None and path.exists():
            parts.append(f"model_size={path.stat().st_size} model_mtime_ns={path.stat().st_mtime_ns}")
    return " ".join(parts)


def _suffix_list_hash() -> str:
    import hashlib

    from tamiltok.segmenter.suffix import SUFFIXES

    return hashlib.blake2b(repr(SUFFIXES).encode("utf-8"), digest_size=8).hexdigest()


def pretokenized_path(clean_dir: Path, segmenter_name: str) -> Path:
    return clean_dir / "pretokenized" / f"{segmenter_name}.txt"
