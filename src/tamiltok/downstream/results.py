"""results/downstream.csv: one row per (model, task, seed), and the mean ± std summary.

Ties: within a task, a tokenizer is tied with the best one when the gap
between their means is smaller than the larger of their two standard
deviations (over seeds). The summary marks the best with ** and ties with *.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

COLUMNS = [
    "date", "git_commit", "tokenizer", "model", "pretrain_steps", "task", "seed", "data_fraction",
    "train_examples", "epochs", "best_epoch", "max_length", "truncated_share", "validation",
    "test_accuracy", "test_macro_f1", "test_entity_precision", "test_entity_recall", "test_entity_f1", "seconds",
]  # fmt: skip
MAIN = {"news": "test_macro_f1", "sentiment": "test_macro_f1", "ner": "test_entity_f1"}


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else str(v)


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f)) != COLUMNS:
                raise SystemExit(f"{path} has different columns; move it aside before appending.")
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: _fmt(row.get(k)) for k in COLUMNS})


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def done(path: Path, model: str, task: str, seed: int, fraction: float) -> bool:
    return any(r["model"] == model and r["task"] == task and r["seed"] == str(seed)
               and float(r["data_fraction"]) == fraction for r in read(path))  # fmt: skip


def summarize(rows: list[dict], data_fraction: float = 1.0) -> str:
    """Markdown: per task, mean ± std over seeds per model, with ties to the best marked."""
    latest: dict[tuple, dict] = {}
    for r in rows:
        if float(r["data_fraction"]) != data_fraction:
            continue
        latest[(r["task"], r["model"], r["seed"])] = r  # a rerun of the same seed replaces the old row
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    tokenizer = {}
    for (task, model, _), r in latest.items():
        groups[(task, model)].append(float(r[MAIN.get(task, "test_macro_f1")]))
        tokenizer[model] = r["tokenizer"]
    out = []
    for task in sorted({t for t, _ in groups}):
        stats = {}
        for (t, model), vals in groups.items():
            if t == task:
                sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
                stats[model] = (statistics.mean(vals), sd, len(vals))
        best = max(stats, key=lambda m: stats[m][0])
        bm, bs, _ = stats[best]
        out += [f"### {task} ({MAIN.get(task, 'test_macro_f1')})", "",
                "| model | tokenizer | mean | std | seeds | |", "|---|---|---|---|---|---|"]  # fmt: skip
        for model in sorted(stats, key=lambda m: -stats[m][0]):
            m, s, n = stats[model]
            if model == best:
                mark = "** best"
            else:
                spread = max(x for x in (s, bs) if x == x) if (s == s or bs == bs) else 0.0
                mark = "* tied" if bm - m < spread else ""
            out.append(f"| {model} | {tokenizer[model]} | {m:.4f} | {s:.4f} | {n} | {mark} |")
        out.append("")
    return "\n".join(out)
