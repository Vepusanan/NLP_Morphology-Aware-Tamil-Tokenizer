"""Real tokenized examples that explain a difference between two tokenizers.

Usage:
    python scripts/examples.py morph-crf-bpe-16k bpe-16k                       # boundaries, on gold test
    python scripts/examples.py morph-crf-bpe-16k bpe-16k --fertility          # token counts, on test.txt
    python scripts/examples.py morph-crf-bpe-16k bpe-16k --out results/examples_bpe16k.md

Boundaries: gold words where one tokenizer's cuts match gold better than the
other's, best for A first, then best for B. Fertility: frequent corpus words
where A uses more tokens than B, weighted by how often they occur.
"""

import argparse
from pathlib import Path

from tamiltok import analysis, registry
from tamiltok.gold import read_gold
from tamiltok.metrics import count_words

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--fertility", action="store_true", help="compare token counts on --text instead")
    p.add_argument("--gold", type=Path, default=ROOT / "data/gold/test.tsv")
    p.add_argument("--text", type=Path, default=ROOT / "data/clean/test.txt")
    p.add_argument("-n", type=int, default=15)
    p.add_argument("--out", type=Path, help="also write the table here as Markdown")
    args = p.parse_args()

    a, b = registry.load(args.a), registry.load(args.b)
    if args.fertility:
        with args.text.open(encoding="utf-8") as f:
            counts = count_words(f)
        rows = analysis.fertility(a, b, counts, args.n)
        header = f"| word | count | {args.a} | tokens | {args.b} | tokens |\n|---|---|---|---|---|---|"
        lines = [f"| {r.word} | {r.count:,} | {r.a} | {r.score_a:.0f} | {r.b} | {r.score_b:.0f} |" for r in rows]
        title = f"Frequent words where {args.a} uses more tokens than {args.b} ({args.text.name})"
    else:
        rows = analysis.boundaries(a, b, read_gold(args.gold), args.n)
        header = f"| word | gold | {args.a} | F1 | {args.b} | F1 |\n|---|---|---|---|---|---|"
        lines = [f"| {r.word} | {r.gold} | {r.a} | {r.score_a:.2f} | {r.b} | {r.score_b:.2f} |" for r in rows]
        title = f"Gold words where the two differ most in boundary F1 ({args.gold.name})"
    text = f"## {title}\n\n{header}\n" + "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
