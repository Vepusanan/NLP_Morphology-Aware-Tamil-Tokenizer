"""Step 8: run evaluate.py for every tokenizer on every test set that exists.

Usage:
    python scripts/run_intrinsic.py --segmenter crf          # the morph-aware tokenizers built on crf
    python scripts/run_intrinsic.py --segmenter crf --dry-run   # list what would run, and what is missing

Test sets (each skipped, with the reason, until its files exist):
    corpus_test  data/clean/test.txt, boundaries on data/gold/test.tsv
    gold_test    the gold test words, each counted once
    srilanka     --srilanka TEXT, boundaries on the gold test rows whose source is srilanka

Tokenizers: word/char/letter, the nine baselines, the morph-aware tokenizers
for --segmenter, the morph-none controls, the reference tokenizers, and the
-oracle variants (gold test only). Ones not trained yet are skipped. Every
run appends to results/intrinsic.csv; plot with scripts/plot_intrinsic.py.

--segmenter defaults to the winner on gold dev in results/segmenters.csv.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from tamiltok import registry
from tamiltok.gold import read_sheet
from tamiltok.train_baselines import ALGORITHMS as BASELINE_ALGORITHMS
from tamiltok.train_baselines import VOCAB_SIZES
from tamiltok.train_baselines import model_name as baseline_name
from tamiltok.train_morph import ALGORITHMS as MORPH_ALGORITHMS
from tamiltok.train_morph import model_name as morph_name

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ["ref-mbert", "ref-xlmr", "ref-indicbert2", "ref-gpt4", "ref-gpt4o"]


def dev_winner(path: Path) -> str | None:
    """The segmenter with the best boundary F1 on gold dev, from its latest row in results/segmenters.csv."""
    if not path.exists():
        return None
    latest: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if Path(row["gold"]).stem == "dev" and row["boundary_f1"]:
                latest[row["segmenter"]] = float(row["boundary_f1"])
    return max(latest, key=latest.get) if latest else None


def available(name: str) -> bool:
    """Whether a tokenizer can load (trained files present); references download on first use."""
    if name in REFERENCES:
        return True
    try:
        registry.load(name)
    except FileNotFoundError:
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenter", help="segmenter of the morph-aware tokenizers (default: the dev winner)")
    p.add_argument("--text", type=Path, default=ROOT / "data/clean/test.txt")
    p.add_argument("--gold", type=Path, default=ROOT / "data/gold/test.tsv")
    p.add_argument("--srilanka", type=Path, default=ROOT / "data/clean/srilanka_test.txt")
    p.add_argument("--srilanka-source", default="srilanka", help="the source name of Sri Lankan gold rows")
    p.add_argument("--no-references", action="store_true", help="skip the five pretrained tokenizers")
    p.add_argument("--out", type=Path, default=ROOT / "results/intrinsic.csv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    segmenter = args.segmenter or dev_winner(ROOT / "results/segmenters.csv")
    if segmenter is None:
        sys.exit("No --segmenter given and no dev results in results/segmenters.csv to pick the winner from.")
    print(f"Morph-aware tokenizers use segmenter: {segmenter}")

    names = ["word", "char", "letter"]
    names += [baseline_name(a, s) for a in BASELINE_ALGORITHMS for s in VOCAB_SIZES]
    morph = [morph_name(seg, a, s) for seg in (segmenter, "none") for a in MORPH_ALGORITHMS for s in VOCAB_SIZES]
    names += morph
    if not args.no_references:
        names += REFERENCES
    oracles = [morph_name(segmenter, a, s) + "-oracle" for a in MORPH_ALGORITHMS for s in VOCAB_SIZES]

    missing = [n for n in names if not available(n)]
    if missing:
        print(f"Not trained, skipped: {', '.join(missing)}")
    names = [n for n in names if n not in missing]

    have_gold = args.gold.exists()
    runs: list[tuple[str, list[str], list[str]]] = []  # test set, tokenizers, evaluate.py arguments
    if args.text.exists():
        extra = ["--gold", str(args.gold)] if have_gold else []
        runs.append(("corpus_test", names, ["--text", str(args.text), *extra]))
    else:
        print(f"corpus_test skipped: {args.text} not found")
    if have_gold:
        ready = [o for o in oracles if available(o)]
        if len(ready) < len(oracles):
            print("Oracle variants skipped (they need the morph models and the gold files in data/gold/): "
                  + ", ".join(o for o in oracles if o not in ready))  # fmt: skip
        runs.append(("gold_test", names + ready, ["--gold", str(args.gold), "--count-gold-words"]))
    else:
        print(f"gold_test skipped: {args.gold} not found (scripts/validate_gold.py --write makes it)")
    if not args.srilanka.exists():
        print(f"srilanka skipped: {args.srilanka} not found")
    else:
        extra = []
        if have_gold and any(r.source == args.srilanka_source for r in read_sheet(args.gold)):
            extra = ["--gold", str(args.gold), "--gold-source", args.srilanka_source]
        else:
            print(f"srilanka: no gold rows with source {args.srilanka_source!r}, so fertility only")
        runs.append(("srilanka", names, ["--text", str(args.srilanka), *extra]))

    for test_set, tokenizers, extra in runs:
        cmd = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--test-set", test_set,
               "--out", str(args.out), *extra, "--tokenizer", *tokenizers]  # fmt: skip
        print(f"\n### {test_set}: {len(tokenizers)} tokenizers")
        if args.dry_run:
            print(" ".join(cmd))
            continue
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
