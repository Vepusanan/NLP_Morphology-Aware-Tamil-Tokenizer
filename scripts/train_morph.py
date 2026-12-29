"""Train the morphology-aware tokenizers: BPE and Unigram at 8k/16k/32k on segmented text.

Usage:
    python scripts/train_morph.py --segmenters suffix          # 6 tokenizers built on the suffix list
    python scripts/train_morph.py --segmenters none suffix morfessor crf bilstm-crf   # the quality curve

"none" is the control: the same HF trainer and pre-tokenizing with no
segmentation, so any gain can be credited to the segmenter, not to the
switch from SentencePiece to HF. Segmenters other than suffix and none must
be trained first (scripts/train_segmenters.py).

All tokenizers train on data/clean/train_tokenizer.txt, the same fixed sample
as the baselines. The pre-tokenized corpus is written once per segmenter to
data/clean/pretokenized/ and reused while its inputs are unchanged. Models go
to models/morph/morph-<segmenter>-<algorithm>-<size>.json.
"""

import argparse
import sys
import time
from pathlib import Path

from tamiltok import segmenter
from tamiltok.registry import MODELS_DIR
from tamiltok.train_morph import (
    ALGORITHMS,
    VOCAB_SIZES,
    load_segmenter,
    model_name,
    model_path,
    pretokenized_path,
    stamp,
    train_hf,
    write_pretokenized,
)
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenters", nargs="+", default=["none", "suffix"], choices=["none", *segmenter.NAMES])
    p.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=ALGORITHMS)
    p.add_argument("--sizes", nargs="+", type=int, default=list(VOCAB_SIZES))
    p.add_argument("--train", type=Path, default=ROOT / "data/clean/train_tokenizer.txt")
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--segmenters-dir", type=Path, default=None, help="default: <models-dir>/segmenters")
    args = p.parse_args()

    if not args.train.exists():
        sys.exit(f"{args.train} not found: run python scripts/train_baselines.py first, which writes it.")
    if args.train.name != "train_tokenizer.txt":
        print(f"Warning: the baselines trained on train_tokenizer.txt, not {args.train.name}.", file=sys.stderr)
    seg_dir = args.segmenters_dir or args.models_dir / "segmenters"

    for seg_name in args.segmenters:
        print(f"Segmenter {seg_name}")
        corpus = pretokenized_path(args.train.parent, seg_name)
        stamp_file = corpus.with_suffix(".source")
        want = stamp(args.train, seg_name, seg_dir)
        if corpus.exists() and stamp_file.exists() and stamp_file.read_text(encoding="utf-8").strip() == want:
            print(f"  reusing {corpus}")
        else:
            start = time.time()
            write_pretokenized(args.train, corpus, load_segmenter(seg_name, seg_dir))
            stamp_file.write_text(want + "\n", encoding="utf-8")
            print(f"  wrote {corpus} in {time.time() - start:.0f}s")
        for algorithm in args.algorithms:
            for size in args.sizes:
                start = time.time()
                out = train_hf(algorithm, size, corpus, model_path(args.models_dir, seg_name, algorithm, size))
                vocab = Tokenizer.from_file(str(out)).get_vocab()
                has = "yes" if "கள்" in vocab else "no"
                print(f"  {model_name(seg_name, algorithm, size)}: {len(vocab):,} tokens, "
                      f"கள் a single token: {has}, {time.time() - start:.0f}s")  # fmt: skip


if __name__ == "__main__":
    main()
