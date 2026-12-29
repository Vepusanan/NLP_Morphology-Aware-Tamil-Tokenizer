"""Mean ± std over seeds per model and task, with ties marked: results/downstream_summary.md.

Usage:
    python scripts/summarize_downstream.py
    python scripts/summarize_downstream.py --data-fraction 0.01 --out /tmp/smoke.md   # the smoke test
"""

import argparse
from pathlib import Path

from tamiltok.downstream.results import read, summarize

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results/downstream.csv")
    p.add_argument("--data-fraction", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=ROOT / "results/downstream_summary.md")
    args = p.parse_args()
    text = "# Downstream results\n\nMean ± std over seeds; ** best, * tied with the best (gap < std).\n\n"
    text += summarize(read(args.results), args.data_fraction)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
