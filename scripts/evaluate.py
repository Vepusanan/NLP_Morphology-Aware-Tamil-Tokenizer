"""Score tokenizers and append one row per tokenizer to results/intrinsic.csv.

Usage:
    python scripts/evaluate.py --tokenizer letter --text data/clean/test.txt --gold data/gold/test.tsv
    python scripts/evaluate.py --tokenizer bpe-8k unigram-8k wordpiece-8k   # several at once

--gold is optional until the gold set exists; without it the boundary columns
are left empty. Rare words are those seen fewer than --rare-threshold times in
--train (default data/clean/train.txt); their counts are cached next to it.
"""

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tamiltok import registry
from tamiltok.metrics import (
    WORDS_VERSION,
    boundary_prf,
    compression,
    count_words,
    cut_positions,
    fertility,
    multi_token_share,
    read_gold,
    reconstructs,
    segment_types,
)

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "date", "git_commit", "tokenizer", "vocab_size", "text", "gold", "rare_threshold",
    "words", "distinct_words", "tokens", "fertility", "multi_token_share",
    "fertility_frequent", "fertility_rare", "rare_word_share",
    "chars_per_token", "bytes_per_token",
    "gold_words", "boundary_precision", "boundary_recall", "boundary_f1",
    "cuts_correct", "cuts_predicted", "cuts_gold", "gold_not_reconstructed",
]  # fmt: skip


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def read_counts(path: Path) -> Counter[str]:
    with path.open(encoding="utf-8") as f:
        return count_words(f)


def train_counts(train: Path) -> Counter[str]:
    """Word counts for the training text, cached in a file next to it."""
    stat = train.stat()
    stamp = f"# source={train.name} size={stat.st_size} mtime_ns={stat.st_mtime_ns} words_version={WORDS_VERSION}"
    cache = train.with_name(train.stem + "_word_counts.tsv")
    if cache.exists():
        with cache.open(encoding="utf-8") as f:
            if f.readline().rstrip("\n") == stamp:
                counts: Counter[str] = Counter()
                for line in f:
                    w, n = line.rstrip("\n").split("\t")
                    counts[w] = int(n)
                return counts
    print(f"Counting words in {rel(train)} (cached for next time)...", file=sys.stderr)
    counts = read_counts(train)
    with cache.open("w", encoding="utf-8", newline="\n") as f:
        f.write(stamp + "\n")
        for w, n in counts.most_common():
            f.write(f"{w}\t{n}\n")
    return counts


def fmt(x: float | int | None) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if x != x else f"{x:.4f}"  # nan -> empty
    return str(x)


def append_row(out: Path, row: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        with out.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        if header != COLUMNS:
            raise SystemExit(f"{rel(out)} has different columns; move it aside or update it before appending.")
    with out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({k: fmt(v) if not isinstance(v, str) else v for k, v in row.items()})


def evaluate(name: str, args: argparse.Namespace, train: Counter[str], counts: Counter[str]) -> dict:
    """Score one tokenizer; returns one CSV row."""
    tok = registry.load(name)
    segmented = segment_types(tok, counts)
    rare = {w: n for w, n in counts.items() if train[w] < args.rare_threshold}
    frequent = {w: n for w, n in counts.items() if train[w] >= args.rare_threshold}
    n_words = sum(counts.values())
    comp = compression(segmented, counts)
    row = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "tokenizer": name,
        "vocab_size": getattr(tok, "vocab_size", None),
        "text": rel(args.text),
        "gold": rel(args.gold) if args.gold else "",
        "rare_threshold": args.rare_threshold,
        "words": n_words,
        "distinct_words": len(counts),
        "tokens": sum(len(segmented[w]) * n for w, n in counts.items()),
        "fertility": fertility(segmented, counts),
        "multi_token_share": multi_token_share(segmented, counts),
        "fertility_frequent": fertility(segmented, frequent),
        "fertility_rare": fertility(segmented, rare),
        "rare_word_share": sum(rare.values()) / n_words if n_words else None,
        "chars_per_token": comp.chars_per_token,
        "bytes_per_token": comp.bytes_per_token,
    }
    if args.gold:
        gold = read_gold(args.gold)
        pieces = [tok.tokenize(word) for word, _ in gold]
        scores = boundary_prf([cut_positions(p) for p in pieces], [cut_positions(m) for _, m in gold])
        row |= {
            "gold_words": len(gold),
            "boundary_precision": scores.precision,
            "boundary_recall": scores.recall,
            "boundary_f1": scores.f1,
            "cuts_correct": scores.correct,
            "cuts_predicted": scores.predicted,
            "cuts_gold": scores.gold,
            # Pieces that don't join back into the word (e.g. [UNK]) make cut positions unreliable.
            "gold_not_reconstructed": sum(not reconstructs(p, w) for p, (w, _) in zip(pieces, gold)),
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, nargs="+", metavar="NAME",
                        help=f"one or more of: {', '.join(registry.names())}")  # fmt: skip
    parser.add_argument("--text", type=Path, default=ROOT / "data/clean/test.txt")
    parser.add_argument("--gold", type=Path, help="gold segmentations, word<TAB>morph morph ...")
    parser.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt")
    parser.add_argument("--rare-threshold", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "results/intrinsic.csv")
    args = parser.parse_args()
    if args.gold and not args.gold.exists():
        parser.error(f"gold file not found: {args.gold}")
    unknown = [n for n in args.tokenizer if n not in registry.names()]
    if unknown:
        parser.error(f"unknown tokenizer(s): {', '.join(unknown)}")

    train = train_counts(args.train)
    counts = read_counts(args.text)
    for name in args.tokenizer:
        start = time.time()
        row = evaluate(name, args, train, counts)
        append_row(args.out, row)
        print(f"== {name}")
        for key in COLUMNS[7:]:
            if key in row:
                print(f"{key:<24} {fmt(row[key])}")
        print(f"Appended to {rel(args.out)} in {time.time() - start:.0f}s\n")


if __name__ == "__main__":
    main()
