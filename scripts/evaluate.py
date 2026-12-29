"""Score tokenizers and append one row per tokenizer to results/intrinsic.csv.

Usage:
    python scripts/evaluate.py --tokenizer letter --text data/clean/test.txt --gold data/gold/test.tsv
    python scripts/evaluate.py --tokenizer bpe-8k unigram-8k wordpiece-8k   # several at once

--gold is optional until the gold set exists; without it the boundary columns
are left empty.

Test sets (scripts/run_intrinsic.py runs them all):
    --test-set corpus_test  --text data/clean/test.txt --gold data/gold/test.tsv
    --test-set gold_test    --gold data/gold/test.tsv --count-gold-words
    --test-set srilanka     --text <Sri Lankan sample> --gold data/gold/test.tsv --gold-source srilanka

--count-gold-words computes fertility over the gold words, each counted once,
instead of over --text. --gold-source scores boundaries on the gold rows from
that source only. Rare words are those seen fewer than --rare-threshold times in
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
from tamiltok.gold import BANDS, read_gold_rows
from tamiltok.metrics import (
    boundary_prf,
    compression,
    count_words,
    cut_positions,
    fertility,
    load_word_counts,
    multi_token_share,
    reconstructs,
    segment_types,
)

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "date", "git_commit", "tokenizer", "test_set", "vocab_size", "text", "gold", "gold_source", "rare_threshold",
    "words", "distinct_words", "tokens", "fertility", "multi_token_share",
    "fertility_frequent", "fertility_rare", "rare_word_share",
    "chars_per_token", "bytes_per_token",
    "gold_words", "boundary_precision", "boundary_recall", "boundary_f1",
    *(f"boundary_f1_{band}" for band in BANDS),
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
    cache = train.with_name(train.stem + "_word_counts.tsv")
    if not cache.exists():
        print(f"Counting words in {rel(train)} (cached for next time)...", file=sys.stderr)
    return load_word_counts(train)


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


def load_gold(args: argparse.Namespace) -> list | None:
    if not args.gold:
        return None
    rows = read_gold_rows(args.gold)
    if args.gold_source:
        rows = [r for r in rows if r.source == args.gold_source]
        if not rows:
            raise SystemExit(f"no rows with source {args.gold_source!r} in {rel(args.gold)}")
    return rows


def evaluate(name: str, args: argparse.Namespace, train: Counter[str], counts: Counter[str],
             gold: list | None = None) -> dict:  # fmt: skip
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
        "test_set": args.test_set,
        "vocab_size": getattr(tok, "vocab_size", None),
        "text": "" if args.count_gold_words else rel(args.text),
        "gold": rel(args.gold) if args.gold else "",
        "gold_source": args.gold_source or "",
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
    if gold is not None:
        pieces = [tok.tokenize(r.word) for r in gold]
        pred = [cut_positions(p) for p in pieces]
        true = [cut_positions(r.pieces) for r in gold]
        scores = boundary_prf(pred, true)
        by_band = {}
        for band in BANDS:
            idx = [i for i, r in enumerate(gold) if r.freq_band == band]
            by_band[f"boundary_f1_{band}"] = boundary_prf([pred[i] for i in idx], [true[i] for i in idx]).f1 if idx else None
        row |= by_band | {
            "gold_words": len(gold),
            "boundary_precision": scores.precision,
            "boundary_recall": scores.recall,
            "boundary_f1": scores.f1,
            "cuts_correct": scores.correct,
            "cuts_predicted": scores.predicted,
            "cuts_gold": scores.gold,
            # Pieces that don't join back into the word (e.g. [UNK]) make cut positions unreliable.
            "gold_not_reconstructed": sum(not reconstructs(p, r.word) for p, r in zip(pieces, gold)),
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, nargs="+", metavar="NAME",
                        help=f"one or more of: {', '.join(registry.names())}")  # fmt: skip
    parser.add_argument("--text", type=Path, default=ROOT / "data/clean/test.txt")
    parser.add_argument("--gold", type=Path, help="final gold file, e.g. data/gold/test.tsv (see data/gold/README.md)")
    parser.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt")
    parser.add_argument("--test-set", help="label for the test_set column (default: the --text file's name)")
    parser.add_argument("--count-gold-words", action="store_true",
                        help="fertility over the gold words, once each, instead of over --text")
    parser.add_argument("--gold-source", help="score boundaries only on gold rows from this source, e.g. srilanka")
    parser.add_argument("--rare-threshold", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "results/intrinsic.csv")
    args = parser.parse_args()
    if args.gold and not args.gold.exists():
        parser.error(f"gold file not found: {args.gold}")
    if (args.count_gold_words or args.gold_source) and not args.gold:
        parser.error("--count-gold-words and --gold-source need --gold")
    if args.test_set is None:
        args.test_set = f"gold_{args.gold.stem}" if args.count_gold_words else args.text.stem
    unknown = [n for n in args.tokenizer if n not in registry.names()]
    if unknown:
        parser.error(f"unknown tokenizer(s): {', '.join(unknown)}")

    train = train_counts(args.train)
    gold = load_gold(args)
    counts = Counter(r.word for r in gold) if args.count_gold_words else read_counts(args.text)
    if args.count_gold_words:
        counts = Counter(dict.fromkeys(counts, 1))  # each gold word once
    for name in args.tokenizer:
        start = time.time()
        row = evaluate(name, args, train, counts, gold)
        append_row(args.out, row)
        print(f"== {name}")
        for key in COLUMNS[9:]:
            if key in row:
                print(f"{key:<24} {fmt(row[key])}")
        print(f"Appended to {rel(args.out)} in {time.time() - start:.0f}s\n")


if __name__ == "__main__":
    main()
