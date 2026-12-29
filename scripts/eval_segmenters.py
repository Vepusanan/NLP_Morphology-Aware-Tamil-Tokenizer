"""Score the trained segmenters on gold dev and append one row each to results/segmenters.csv.

Usage:
    python scripts/eval_segmenters.py                      # every trained segmenter, on gold dev
    python scripts/eval_segmenters.py --segmenters suffix crf
    python scripts/eval_segmenters.py --gold data/gold/test.tsv --final   # once, at the very end

Pick the winner by boundary F1 on dev. Test needs --final: score it once,
after every choice is made. --errors N writes up to N wrong words per
segmenter (a fixed random sample) to results/segmenter_errors_<split>.tsv,
with an empty category column for the error analysis.
"""

import argparse
import csv
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tamiltok import segmenter
from tamiltok.gold import BANDS, SURFACE_SEP, read_gold_rows
from tamiltok.segmenter.scoring import errors, score

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "date", "git_commit", "segmenter", "gold", "words", "exact_match",
    "boundary_precision", "boundary_recall", "boundary_f1",
    "cuts_correct", "cuts_predicted", "cuts_gold",
    *(f"f1_{b}" for b in BANDS), "f1_by_source", "not_reconstructed",
]  # fmt: skip


def git_commit() -> str:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def fmt(x) -> str:
    if isinstance(x, float):
        return "" if x != x else f"{x:.4f}"
    return str(x)


def append_row(out: Path, row: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        with out.open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f)) != COLUMNS:
                sys.exit(f"{out} has different columns; move it aside before appending.")
    with out.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: fmt(v) for k, v in row.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenters", nargs="+", choices=segmenter.NAMES, help="default: every trained one")
    p.add_argument("--gold", type=Path, default=ROOT / "data/gold/dev.tsv")
    p.add_argument("--final", action="store_true", help="allow scoring gold test")
    p.add_argument("--models-dir", type=Path, default=segmenter.models_dir())
    p.add_argument("--out", type=Path, default=ROOT / "results/segmenters.csv")
    p.add_argument("--errors", type=int, default=50, help="wrong words to sample per segmenter (0: none)")
    args = p.parse_args()

    split = args.gold.stem
    if split == "test" and not args.final:
        sys.exit("This is gold test. Score it once, at the end, with --final. Choose the winner on dev.")
    if split == "train":
        print("Warning: scoring on gold train, which the supervised segmenters learned from.", file=sys.stderr)

    rows = read_gold_rows(args.gold)
    try:
        gold_name = str(args.gold.resolve().relative_to(ROOT))
    except ValueError:
        gold_name = str(args.gold)
    names = args.segmenters or [
        n for n in segmenter.NAMES if (path := segmenter.model_path(n, args.models_dir)) is None or path.exists()
    ]
    skipped = [n for n in segmenter.NAMES if n not in names and not args.segmenters]
    if skipped:
        print(f"Not trained yet, skipped: {', '.join(skipped)}", file=sys.stderr)

    date, commit = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), git_commit()
    rng = random.Random(42)
    error_rows = []
    print(f"{len(rows):,} words in {gold_name}\n")
    print(f"{'segmenter':<18} {'P':>6} {'R':>6} {'F1':>6} {'exact':>6}  " + " ".join(f"{b:>8}" for b in BANDS))
    for name in names:
        result = score(segmenter.load(name, args.models_dir), rows)
        s = result.boundaries
        append_row(args.out, {
            "date": date, "git_commit": commit, "segmenter": name, "gold": gold_name,
            "words": result.words, "exact_match": result.exact_match,
            "boundary_precision": s.precision, "boundary_recall": s.recall, "boundary_f1": s.f1,
            "cuts_correct": s.correct, "cuts_predicted": s.predicted, "cuts_gold": s.gold,
            **{f"f1_{b}": result.f1_by_band.get(b, float("nan")) for b in BANDS},
            "f1_by_source": " ".join(f"{k}={fmt(v)}" for k, v in result.f1_by_source.items()),
            "not_reconstructed": result.not_reconstructed,
        })  # fmt: skip
        bands = " ".join(f"{fmt(result.f1_by_band.get(b, float('nan'))):>8}" for b in BANDS)
        print(f"{name:<18} {fmt(s.precision):>6} {fmt(s.recall):>6} {fmt(s.f1):>6} {fmt(result.exact_match):>6}  {bands}")
        wrong = errors(rows, result.predictions)
        error_rows += [(name, r, pred) for r, pred in rng.sample(wrong, min(args.errors, len(wrong)))]

    print(f"\nAppended {len(names)} row(s) to {args.out}")
    if args.errors and error_rows:
        out = args.out.with_name(f"segmenter_errors_{split}.tsv")
        with out.open("w", encoding="utf-8", newline="\n") as f:
            f.write("segmenter\tword\tfreq_band\tsource\tgold\tpredicted\tcategory\n")
            for name, r, pred in error_rows:
                f.write(f"{name}\t{r.word}\t{r.freq_band}\t{r.source}\t{SURFACE_SEP.join(r.pieces)}\t{SURFACE_SEP.join(pred)}\t\n")
        print(f"Wrote {len(error_rows)} sampled errors to {out}")


if __name__ == "__main__":
    main()
