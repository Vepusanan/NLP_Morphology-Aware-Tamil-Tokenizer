"""Train the segmenters on gold train and save them to models/segmenters/.

Usage:
    python scripts/train_segmenters.py                       # all of them
    python scripts/train_segmenters.py --only crf bilstm-crf

Morfessor learns from the corpus word list (data/clean/train.txt, counts
cached next to it); the semi-supervised Morfessor, CRF and BiLSTM-CRF also
use gold train. bilstm-crf-silver needs the unsupervised Morfessor saved
first, so with no --only the order below handles it.

Rough times on a laptop CPU: Morfessor 5-10 min each on ~270k word types,
CRF under a minute, BiLSTM-CRF a few minutes (silver pretraining adds more).
"""

import argparse
import sys
import time
from pathlib import Path

from tamiltok import segmenter
from tamiltok.gold import read_gold
from tamiltok.metrics import load_word_counts
from tamiltok.segmenter.training import save, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=segmenter.NAMES, help="train just these")
    p.add_argument("--gold-train", type=Path, default=ROOT / "data/gold/train.tsv")
    p.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt", help="corpus for word counts")
    p.add_argument("--models-dir", type=Path, default=segmenter.models_dir())
    p.add_argument("--morfessor-min-count", type=int, default=5, help="corpus words seen fewer times are left out")
    p.add_argument("--silver", type=int, default=50_000, help="corpus words given silver labels")
    args = p.parse_args()

    if args.gold_train.stem in ("dev", "test"):
        sys.exit(f"Refusing to train on {args.gold_train.name}: segmenters train on gold train only.")
    names = args.only or list(segmenter.NAMES)
    gold = read_gold(args.gold_train)
    print(f"Gold train: {len(gold):,} words from {args.gold_train}")
    needs_counts = any(n.startswith("morfessor") or n == "bilstm-crf-silver" for n in names)
    counts = load_word_counts(args.train) if needs_counts else None

    for name in names:
        print(f"Training {name}...")
        start = time.time()
        seg = train(name, gold, counts, args.models_dir, args.morfessor_min_count, args.silver)
        path = save(seg, name, args.models_dir)
        where = f"saved to {path}" if path else "nothing to save"
        print(f"  done in {time.time() - start:.0f}s, {where}")


if __name__ == "__main__":
    main()
