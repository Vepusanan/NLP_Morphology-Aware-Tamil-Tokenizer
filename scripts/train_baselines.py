"""Train the nine baseline tokenizers (BPE, Unigram, WordPiece x 8k, 16k, 32k).

Usage:
    python scripts/train_baselines.py                      # all nine
    python scripts/train_baselines.py --algorithms bpe --sizes 8000

All nine train on one file: a fixed random sample of --sample-sentences lines
from data/clean/train.txt (seed 42), written to data/clean/train_tokenizer.txt.
Pass --sample-sentences 0 to train on all of train.txt instead.
"""

import argparse
import time
from pathlib import Path

from tamiltok.registry import MODELS_DIR
from tamiltok.train_baselines import ALGORITHMS, VOCAB_SIZES, make_training_sample, model_name, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt")
    parser.add_argument("--sample-sentences", type=int, default=750_000)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(VOCAB_SIZES))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    train_file = args.train
    if args.sample_sentences:
        train_file = args.train.with_name(f"{args.train.stem}_tokenizer.txt")
        stamp = train_file.with_suffix(".source")
        want = f"{args.train.name} size={args.train.stat().st_size} sentences={args.sample_sentences} seed=42\n"
        if not train_file.exists() or not stamp.exists() or stamp.read_text(encoding="utf-8") != want:
            print(f"Writing {args.sample_sentences:,}-sentence training sample to {train_file.name}...")
            make_training_sample(args.train, train_file, args.sample_sentences)
            stamp.write_text(want, encoding="utf-8")
    print(f"Training on {train_file} ({train_file.stat().st_size / 1e6:.0f} MB)")

    for algorithm in args.algorithms:
        for size in args.sizes:
            start = time.time()
            out = train(algorithm, size, train_file, args.models_dir)
            print(f"{model_name(algorithm, size):<15} {time.time() - start:6.0f}s  -> {out}")


if __name__ == "__main__":
    main()
