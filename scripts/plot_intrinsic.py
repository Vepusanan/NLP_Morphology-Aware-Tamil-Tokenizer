"""Plot results/intrinsic.csv and write a summary table. Run after scripts/run_intrinsic.py.

Writes to results/figures/:
    fertility_vs_vocab.png        fertility on corpus test, per algorithm and vocabulary size
    fertility_rare_vs_vocab.png   the same for words seen fewer than 5 times in train
    boundary_f1_vs_vocab.png      boundary F1 on the gold test words (with the oracle)
    boundary_f1_rare_vs_vocab.png boundary F1 on rare gold words
    srilanka_fertility_change.png how much fertility rises on Sri Lankan Tamil, per tokenizer
and results/intrinsic_summary.md, the numbers behind every figure.
A figure whose data isn't there yet is skipped.
"""

import argparse
from pathlib import Path

from tamiltok.report import gap_figure, latest_rows, line_figure, summary_table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results/intrinsic.csv")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    args = p.parse_args()

    rows = latest_rows(args.results)
    d = args.out_dir
    made = [
        line_figure(rows, "corpus_test", "fertility", "tokens per word",
                    "Fertility on corpus test (lower is shorter)", d / "fertility_vs_vocab.png"),
        line_figure(rows, "corpus_test", "fertility_rare", "tokens per word",
                    "Fertility on rare words (seen < 5 times in train)", d / "fertility_rare_vs_vocab.png"),
        line_figure(rows, "gold_test", "boundary_f1", "boundary F1",
                    "Boundary F1 against gold test segmentations", d / "boundary_f1_vs_vocab.png"),
        line_figure(rows, "gold_test", "boundary_f1_rare", "boundary F1",
                    "Boundary F1 on rare gold words", d / "boundary_f1_rare_vs_vocab.png"),
        gap_figure(rows, "corpus_test", "srilanka", "fertility",
                   "Fertility on Sri Lankan Tamil vs corpus test", d / "srilanka_fertility_change.png"),
    ]  # fmt: skip
    for path in made:
        if path:
            print(f"wrote {path}")
    summary = args.results.with_name("intrinsic_summary.md")
    summary.write_text(f"# Intrinsic comparison\n\nFrom {args.results.name}, latest row per tokenizer and test set.\n\n"
                       + summary_table(rows), encoding="utf-8")  # fmt: skip
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
