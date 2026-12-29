"""Print how each tokenizer splits a list of Tamil words, side by side.

Usage:
    python scripts/compare_pieces.py                          # built-in 10 words, all baselines
    python scripts/compare_pieces.py --words வீடுகள் மரங்கள் --tokenizer bpe-8k ref-xlmr
    python scripts/compare_pieces.py --out results/pieces.md  # also save as a Markdown table

Pieces are joined with "|". ▁ and ## markers are removed so the cuts are easy
to compare; byte pieces that end mid-character are shown as «b:hex».
"""

import argparse
from pathlib import Path

from tamiltok import registry
from tamiltok.metrics import strip_marker
from tamiltok.normalize import normalize

# (word, English meaning, morphemes as a rough guide). The guide splits are not gold:
# check them against a grammar before quoting them.
WORDS = [
    ("வீடுகள்", "houses", "வீடு + கள் (plural)"),
    ("வீடுகளில்", "in the houses", "வீடு + கள் + இல் (locative)"),
    ("மரங்கள்", "trees", "மரம் + கள் (ம் becomes ங்)"),
    ("பள்ளிக்கு", "to school", "பள்ளி + க்கு (dative)"),
    ("குழந்தைகளுக்கு", "to the children", "குழந்தை + கள் + உக்கு (dative)"),
    ("அரசாங்கத்தின்", "of the government", "அரசாங்கம் + அத்து + இன் (genitive)"),
    ("படித்தான்", "he studied", "படி + த்த் (past) + ஆன் (he)"),
    ("போகிறேன்", "I am going", "போ + கிறு (present) + ஏன் (I)"),
    ("வந்தார்கள்", "they came", "வா/வந் + த் (past) + ஆர் + கள்"),
    ("சொல்லப்பட்டது", "it was said", "சொல் + ல + ப்படு (passive) + ட்ட் + அது"),
]

DEFAULT_TOKENIZERS = [f"{a}-{k}k" for a in ("bpe", "unigram", "wordpiece") for k in (8, 16, 32)]


def show(pieces: list) -> str:
    if pieces and isinstance(pieces[0], bytes):
        out = []
        for p in pieces:
            try:
                out.append(p.decode("utf-8"))
            except UnicodeDecodeError:
                out.append(f"«b:{p.hex()}»")
        return "|".join(out)
    return "|".join(s for s in (strip_marker(p) for p in pieces) if s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", nargs="+", help="words to split (default: the built-in 10)")
    parser.add_argument("--tokenizer", nargs="+", default=DEFAULT_TOKENIZERS, metavar="NAME")
    parser.add_argument("--out", type=Path, help="also write a Markdown table here")
    args = parser.parse_args()

    words = [(normalize(w), "", "") for w in args.words] if args.words else WORDS
    toks = {name: registry.load(name) for name in args.tokenizer}
    header = ["word", "meaning", "guide"] + list(toks)
    rows = [[w, meaning, guide] + [show(t.tokenize(w)) for t in toks.values()] for w, meaning, guide in words]

    # Terminal: one block per word, so long Tamil strings don't wrap into a mess.
    width = max(map(len, toks))
    for w, meaning, guide, *splits in rows:
        print(f"\n{w}  {meaning}  [{guide}]" if meaning else f"\n{w}")
        for name, s in zip(toks, splits):
            print(f"  {name:<{width}}  {s}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
