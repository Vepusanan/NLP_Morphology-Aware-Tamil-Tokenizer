"""Pretrain a tiny BERT with masked language modelling, for one tokenizer. Resumable.

Usage:
    python scripts/pretrain_mlm.py --tokenizer bpe-16k                      # local, models/mlm/bpe-16k
    python scripts/pretrain_mlm.py --tokenizer bpe-16k \\
        --out-dir /content/drive/MyDrive/tamiltok/mlm --max-minutes 200     # Colab: checkpoints on Drive
    python scripts/pretrain_mlm.py --tokenizer bpe-16k --data-fraction 0.01 --max-steps 200   # smoke test
    python scripts/pretrain_mlm.py --lengths bpe-16k unigram-16k morph-crf-bpe-16k   # length check only

If the run stops (Colab disconnects, or --max-minutes runs out), run the same
command again: it resumes from <out-dir>/<run>/checkpoint.pt at the same step,
with the same data order and masks. The finished model is in <run>/final/.

All settings are in --config (configs/mlm_tiny.json). Keep them identical for
every tokenizer; only --tokenizer changes. The encoded corpus is cached in
<out-dir>/encoded/ so a restart doesn't re-tokenize.

Sequence length: max_length (256 tokens) is the same for every tokenizer.
--lengths prints each tokenizer's 50th/95th/99th percentile and the share
of sentences that would be cut; check it is well under 1% for all five
before launching, and report the numbers.
"""

import argparse
import json
import sys
from pathlib import Path

from tamiltok.downstream import corpus
from tamiltok.downstream.encoding import WordEncoder
from tamiltok.downstream.mlm import PretrainConfig, pretrain
from tamiltok.registry import MODELS_DIR

ROOT = Path(__file__).resolve().parents[1]


def fraction_tag(fraction: float) -> str:
    return "full" if fraction >= 1.0 else f"frac{fraction:g}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", help="e.g. bpe-16k, wordpiece-16k, morph-crf-bpe-16k")
    p.add_argument("--lengths", nargs="+", metavar="TOKENIZER", help="only print sequence-length statistics")
    p.add_argument("--config", type=Path, default=ROOT / "configs/mlm_tiny.json")
    p.add_argument("--out-dir", type=Path, default=MODELS_DIR / "mlm")
    p.add_argument("--run-name", help="default: the tokenizer name, plus the fraction if below 1")
    p.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt")
    p.add_argument("--dev", type=Path, default=ROOT / "data/clean/dev.txt")
    p.add_argument("--data-fraction", type=float, default=1.0, help="share of train.txt sentences (0.01 = 1%%)")
    p.add_argument("--max-steps", type=int, help="override the config (for smoke tests)")
    p.add_argument("--max-minutes", type=float, default=0, help="save and stop after this long (0: no limit)")
    p.add_argument("--device", default="auto", help="auto (cuda if available, else cpu), cuda, cpu or mps")
    args = p.parse_args()
    cfg = PretrainConfig.from_json(args.config, max_steps=args.max_steps)
    tag = fraction_tag(args.data_fraction)

    if args.lengths:
        print(f"{'tokenizer':<26} {'tok/word':>8} {'p50':>6} {'p95':>6} {'p99':>6} {'max':>6} "
              f"{'cut at ' + str(cfg.max_length):>11}")  # fmt: skip
        for name in args.lengths:
            enc = WordEncoder(name)
            data = corpus.build(enc, args.train, args.data_fraction, args.out_dir / "encoded" / name / tag,
                                log=lambda _: None)  # fmt: skip
            s = corpus.length_stats(data.lengths(), data.words, cfg.max_length)
            print(f"{name:<26} {s['tokens_per_word']:>8.2f} {s['p50']:>6.0f} {s['p95']:>6.0f} {s['p99']:>6.0f} "
                  f"{s['max']:>6} {100 * s['truncated_share']:>10.2f}%")  # fmt: skip
        return
    if not args.tokenizer:
        p.error("--tokenizer is required (or use --lengths)")

    run = args.run_name or (args.tokenizer if tag == "full" else f"{args.tokenizer}-{tag}")
    run_dir = args.out_dir / run
    if (run_dir / "final" / "pretrain_summary.json").exists():
        print(f"{run_dir}/final already exists: nothing to do.")
        return
    print(f"Run {run} -> {run_dir}")
    enc = WordEncoder(args.tokenizer)
    data = corpus.build(enc, args.train, args.data_fraction, args.out_dir / "encoded" / args.tokenizer / tag)
    dev = corpus.build(enc, args.dev, 1.0, args.out_dir / "encoded" / args.tokenizer / f"dev{cfg.eval_sentences}",
                       limit=cfg.eval_sentences)  # fmt: skip
    s = corpus.length_stats(data.lengths(), data.words, cfg.max_length)
    print(f"  {s['tokens_per_word']:.2f} tokens/word; p99 {s['p99']:.0f} tokens; "
          f"{100 * s['truncated_share']:.2f}% of sentences cut at {cfg.max_length}")  # fmt: skip
    if s["truncated_share"] > 0.01:
        print(f"  Warning: more than 1% of sentences are cut; consider raising max_length for every run.",
              file=sys.stderr)  # fmt: skip
    finished = pretrain(enc, data, dev, cfg, run_dir, args.device, args.max_minutes)
    if finished:
        summary = json.loads((run_dir / "final" / "pretrain_summary.json").read_text(encoding="utf-8"))
        print(f"  dev MLM loss {summary['dev_mlm_loss']:.4f} (not comparable across tokenizers)")
    else:
        sys.exit(3)  # stopped early: not an error, but not done


if __name__ == "__main__":
    main()
