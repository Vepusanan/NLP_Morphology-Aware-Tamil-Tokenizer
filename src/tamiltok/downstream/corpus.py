"""The pretraining text, encoded once per tokenizer and cached as two numpy arrays.

The same sentences go to every tokenizer: a fixed random fraction of
train.txt (seed 42), one example per sentence. Since every tokenizer sees the
same sentences in the same order with the same batch size, "the same number
of passes over the text" is also the same number of optimizer steps.

Cache layout, <cache>/<tokenizer>/<tag>/:
    tokens.npy   all token ids, one sentence after another (int32)
    offsets.npy  where each sentence starts; sentence i is tokens[offsets[i]:offsets[i+1]]
    words.npy    words per sentence
    meta.json    what it was built from, and length percentiles
"""

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tamiltok.downstream.encoding import WordEncoder


def sample_lines(path: Path, fraction: float, seed: int = 42, limit: int | None = None) -> Iterator[str]:
    """A fixed random fraction of the non-empty lines (the same lines for every tokenizer), at most limit."""
    rng = random.Random(seed)
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            keep = fraction >= 1.0 or rng.random() < fraction
            line = line.strip()
            if keep and line:
                yield line
                n += 1
                if limit is not None and n >= limit:
                    return


@dataclass
class Encoded:
    tokens: np.ndarray
    offsets: np.ndarray
    words: np.ndarray
    meta: dict

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def sentence(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)


def length_stats(lengths: np.ndarray, words: np.ndarray, max_length: int | None = None) -> dict:
    """Percentiles of tokens per sentence, counting [CLS] and [SEP], and the share cut at max_length."""
    with_specials = lengths + 2
    stats = {f"p{q}": float(np.percentile(with_specials, q)) for q in (50, 90, 95, 99)}
    stats |= {"max": int(with_specials.max()), "sentences": int(len(lengths)), "words": int(words.sum()),
              "tokens": int(lengths.sum()), "tokens_per_word": float(lengths.sum() / max(1, words.sum()))}  # fmt: skip
    if max_length:
        stats["truncated_share"] = float((with_specials > max_length).mean())
    return stats


def build(encoder: WordEncoder, text: Path, fraction: float, out_dir: Path, seed: int = 42,
          limit: int | None = None, log=print) -> Encoded:  # fmt: skip
    """Encode the sampled sentences of text, or load them if already cached with the same inputs."""
    source = {"text": text.name, "size": text.stat().st_size, "mtime_ns": text.stat().st_mtime_ns,
              "fraction": fraction, "seed": seed, "limit": limit, **encoder.info()}  # fmt: skip
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("source") == source:
            log(f"  reusing encoded corpus in {out_dir}")
            return load(out_dir)
    log(f"  encoding {text.name} (fraction {fraction}) with {encoder.name}...")
    tokens: list[int] = []
    offsets = [0]
    words = []
    for line in sample_lines(text, fraction, seed, limit):
        ws = line.split()
        tokens.extend(encoder.words(ws)[0])
        offsets.append(len(tokens))
        words.append(len(ws))
    enc = Encoded(np.asarray(tokens, dtype=np.int32), np.asarray(offsets, dtype=np.int64),
                  np.asarray(words, dtype=np.int32), {})  # fmt: skip
    enc.meta = {"source": source, "lengths": length_stats(enc.lengths(), enc.words)}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "tokens.npy", enc.tokens)
    np.save(out_dir / "offsets.npy", enc.offsets)
    np.save(out_dir / "words.npy", enc.words)
    meta_path.write_text(json.dumps(enc.meta, indent=2, ensure_ascii=False), encoding="utf-8")  # written last
    return enc


def load(out_dir: Path) -> Encoded:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return Encoded(np.load(out_dir / "tokens.npy"), np.load(out_dir / "offsets.npy"), np.load(out_dir / "words.npy"),
                   meta)  # fmt: skip
