"""Fine-tune a pretrained tiny BERT on one task, for one or more seeds; append to results/downstream.csv.

Usage:
    python scripts/finetune.py --model bpe-16k --task news --seed 1 2 3
    python scripts/finetune.py --model bpe-16k --task ner --seed 1 --out-dir /content/drive/MyDrive/tamiltok/mlm
    python scripts/finetune.py --model scratch --tokenizer bpe-16k --task news --seed 1   # no-pretraining fallback

--model is a run name under --out-dir (its final/ folder is loaded) or a path
to a run folder. Its tokenizer is read from the run. "scratch" trains a
randomly initialised 2-layer BERT of the same width instead (the fallback
when pretraining isn't possible).

A (model, task, seed) already in the results file is skipped, so a whole
batch can be rerun after a disconnect; an interrupted run resumes from its
last finished epoch. Tasks: news (macro F1, accuracy), ner (entity F1),
sentiment (macro F1).
"""

import argparse
import json
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from tamiltok.downstream import results, tasks
from tamiltok.downstream.encoding import WordEncoder
from tamiltok.downstream.finetune import FinetuneConfig, finetune
from tamiltok.downstream.mlm import PretrainConfig
from tamiltok.registry import MODELS_DIR

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="pretraining run name or folder, or 'scratch'")
    p.add_argument("--tokenizer", help="needed with --model scratch")
    p.add_argument("--task", required=True, choices=tasks.TASKS)
    p.add_argument("--seed", type=int, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, default=MODELS_DIR / "mlm", help="where pretraining runs live")
    p.add_argument("--results", type=Path, default=ROOT / "results/downstream.csv")
    p.add_argument("--data-fraction", type=float, default=1.0, help="share of the task's train split")
    p.add_argument("--epochs", type=int, help="override (default 5)")
    p.add_argument("--scratch-layers", type=int, default=2)
    p.add_argument("--force", action="store_true", help="rerun seeds already in the results file")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = FinetuneConfig()
    if args.epochs:
        cfg = replace(cfg, epochs=args.epochs)
    pretrained, scratch_cfg, steps = None, None, 0
    if args.model == "scratch":
        if not args.tokenizer:
            p.error("--model scratch needs --tokenizer")
        tokenizer, model_name = args.tokenizer, f"scratch-{args.tokenizer}"
        scratch_cfg = replace(PretrainConfig(), num_layers=args.scratch_layers, max_length=cfg.max_length)
    else:
        run_dir = Path(args.model) if Path(args.model).is_dir() else args.out_dir / args.model
        pretrained = run_dir / "final"
        if not (pretrained / "pretrain_summary.json").exists():
            p.error(f"{pretrained} has no finished model; run scripts/pretrain_mlm.py first")
        summary = json.loads((pretrained / "pretrain_summary.json").read_text(encoding="utf-8"))
        tokenizer, model_name, steps = summary["encoder"]["tokenizer"], run_dir.name, summary["steps"]
        cfg = replace(cfg, max_length=summary["config"]["max_length"])
    encoder = WordEncoder(tokenizer)
    if pretrained is not None and encoder.info() != summary["encoder"]:
        p.error(f"{tokenizer} no longer matches the tokenizer {model_name} was pretrained with "
                f"({encoder.info()} vs {summary['encoder']})")  # fmt: skip

    task = tasks.load(args.task)
    task.splits["train"] = tasks.subsample(task.splits["train"], args.data_fraction)
    for seed in args.seed:
        if not args.force and results.done(args.results, model_name, args.task, seed, args.data_fraction):
            print(f"{model_name} {args.task} seed {seed}: already in {args.results.name}, skipped")
            continue
        print(f"{model_name} ({tokenizer}) on {args.task}, seed {seed}")
        work = args.out_dir / "finetune" / model_name / f"{args.task}-frac{args.data_fraction:g}" / f"seed{seed}"
        out = finetune(task, encoder, seed, cfg, work, pretrained, scratch_cfg, args.device)
        test = out["test"]
        results.append(args.results, {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_commit": git_commit(),
            "tokenizer": tokenizer, "model": model_name, "pretrain_steps": steps, "task": args.task, "seed": seed,
            "data_fraction": args.data_fraction, "train_examples": out["train_examples"], "epochs": cfg.epochs,
            "best_epoch": out["best_epoch"], "max_length": cfg.max_length, "truncated_share": out["truncated_share"],
            "validation": out["validation"], "test_accuracy": test.get("accuracy"),
            "test_macro_f1": test.get("macro_f1"), "test_entity_precision": test.get("entity_precision"),
            "test_entity_recall": test.get("entity_recall"), "test_entity_f1": test.get("entity_f1"),
            "seconds": round(out["seconds"]),
        })  # fmt: skip
        shutil.rmtree(work, ignore_errors=True)  # the row is written; the checkpoint is no longer needed
        print(f"  test: {', '.join(f'{k} {v:.4f}' for k, v in test.items())}")


if __name__ == "__main__":
    main()
