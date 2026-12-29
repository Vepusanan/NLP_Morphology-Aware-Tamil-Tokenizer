"""Run all of Step 9: pretrain every tokenizer's BERT, then fine-tune each on every task and seed.

Usage:
    python scripts/run_downstream.py --segmenter crf --data-fraction 0.01 --seeds 1     # smoke test first
    python scripts/run_downstream.py --segmenter crf --out-dir /content/drive/MyDrive/tamiltok/mlm \\
        --max-minutes 200                                                             # full runs on Colab

Five tokenizers at --size (default 16k): bpe, unigram, wordpiece, and
morph-<segmenter>-bpe / -unigram. Everything is resumable, so after a
disconnect run the same command again: finished pretraining runs and
finished (model, task, seed) rows are skipped. --max-minutes stops a
pretraining run cleanly before a Colab session ends.

With --scratch, fine-tunes randomly initialised 2-layer models instead (the
no-pretraining fallback).
"""

import argparse
import subprocess
import sys
from pathlib import Path

from tamiltok.downstream.tasks import TASKS
from tamiltok.registry import MODELS_DIR

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenter", required=True, help="segmenter of the morph-aware tokenizers (the dev winner)")
    p.add_argument("--size", default="16k")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--data-fraction", type=float, default=1.0, help="for pretraining text and task training data")
    p.add_argument("--out-dir", type=Path, default=MODELS_DIR / "mlm")
    p.add_argument("--results", type=Path, default=ROOT / "results/downstream.csv")
    p.add_argument("--config", type=Path, default=ROOT / "configs/mlm_tiny.json")
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--max-steps", type=int, help="cap pretraining steps (smoke tests only; full runs use the config)")
    p.add_argument("--scratch", action="store_true", help="no pretraining: fine-tune random 2-layer models")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    tokenizers = [f"bpe-{args.size}", f"unigram-{args.size}", f"wordpiece-{args.size}",
                  f"morph-{args.segmenter}-bpe-{args.size}", f"morph-{args.segmenter}-unigram-{args.size}"]  # fmt: skip
    py = sys.executable
    frac = ["--data-fraction", str(args.data_fraction)]
    common = ["--out-dir", str(args.out_dir), "--device", args.device]
    if not args.scratch:
        print("== Length check (report these numbers)", flush=True)
        subprocess.run([py, str(ROOT / "scripts/pretrain_mlm.py"), "--config", str(args.config), *frac, *common[:2],
                        "--lengths", *tokenizers], check=True)  # fmt: skip
        for tok in tokenizers:
            print(f"\n== Pretraining {tok}", flush=True)
            cmd = [py, str(ROOT / "scripts/pretrain_mlm.py"), "--tokenizer", tok, "--config", str(args.config),
                   *frac, *common, "--max-minutes", str(args.max_minutes)]  # fmt: skip
            if args.max_steps:
                cmd += ["--max-steps", str(args.max_steps)]
            code = subprocess.run(cmd).returncode
            if code == 3:
                sys.exit("Stopped early to stay within --max-minutes. Run the same command again to resume.")
            if code:
                sys.exit(code)
    for tok in tokenizers:
        model = ["--model", "scratch", "--tokenizer", tok] if args.scratch else [
            "--model", tok if args.data_fraction >= 1 else f"{tok}-frac{args.data_fraction:g}"]
        for task in args.tasks:
            print(f"\n== Fine-tuning {tok} on {task}", flush=True)
            subprocess.run([py, str(ROOT / "scripts/finetune.py"), *model, "--task", task, "--seed",
                            *map(str, args.seeds), *frac, *common, "--results", str(args.results)], check=True)  # fmt: skip
    print("\nDone. Summarize with: python scripts/summarize_downstream.py"
          + (f" --data-fraction {args.data_fraction:g}" if args.data_fraction < 1 else ""))  # fmt: skip


if __name__ == "__main__":
    main()
