"""Check annotation sheets, measure annotator agreement, and build the final gold files.

Usage:
    python scripts/validate_gold.py                 # check data/gold/annotate_*.tsv, report agreement
    python scripts/validate_gold.py --write         # also write data/gold/{train,dev,test}.tsv

Checks every row: the surface pieces must join back into the word exactly,
no piece may start with ் (that would split a consonant from its pulli), and
pieces with no Tamil letter are flagged. Then, on words done by more than one
annotator: exact agreement, boundary F1 (with metrics.py) and Cohen's kappa
over every possible cut position, overall and for pilot words separately.

Disagreements are written to data/gold/disagreements.tsv. Settle each one
together and put the final answer in data/gold/adjudicated.tsv (same columns
as a sheet). --write refuses to run while any row has an error, any word is
unfinished, or any disagreement is unsettled.
"""

import argparse
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from tamiltok.gold import COLUMNS, Row, agreement, check_row, merge, read_sheet, write_sheet

ROOT = Path(__file__).resolve().parents[1]


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheets", nargs="*", type=Path, help="default: data/gold/annotate_*.tsv")
    parser.add_argument("--gold-dir", type=Path, default=ROOT / "data/gold")
    parser.add_argument("--write", action="store_true", help="write train/dev/test.tsv if everything is clean")
    parser.add_argument("--max-messages", type=int, default=30, help="per kind; 0 for all")
    args = parser.parse_args()

    sheets = args.sheets or sorted(args.gold_dir.glob("annotate_*.tsv"))
    if not sheets:
        sys.exit(f"no sheets found in {show(args.gold_dir)}; run scripts/sample_words.py first")
    candidates_path = args.gold_dir / "candidates.tsv"
    adjudicated_path = args.gold_dir / "adjudicated.tsv"

    # 1. Check every row.
    rows: list[Row] = []
    errors: list[str] = []
    warnings: list[str] = []
    for path in sheets:
        sheet = read_sheet(path)
        seen = Counter(r.word for r in sheet)
        errors += [f"{show(path)}: {w!r} appears {n} times" for w, n in seen.items() if n > 1]
        for r in sheet:
            e, w = check_row(r)
            errors += [f"{r.where}  {r.word}  {m}" for m in e]
            warnings += [f"{r.where}  {r.word}  {m}" for m in w]
        status = Counter("done" if r.done else "todo" for r in sheet)
        unsure = sum(bool(r.note) for r in sheet if r.done)
        print(f"{show(path)}: {len(sheet):,} words, {status['done']:,} done, {status['todo']:,} to do, {unsure:,} with a note")
        rows += sheet

    adjudicated: dict[str, Row] = {}
    if adjudicated_path.exists():
        for r in read_sheet(adjudicated_path):
            e, w = check_row(r)
            if not r.done:
                e.append("no surface segmentation")
            errors += [f"{r.where}  {r.word}  {m}" for m in e]
            warnings += [f"{r.where}  {r.word}  {m}" for m in w]
            adjudicated[r.word] = r

    def report(kind: str, messages: list[str]) -> None:
        if not messages:
            return
        print(f"\n{len(messages):,} {kind}:")
        limit = args.max_messages or len(messages)
        for m in messages[:limit]:
            print(f"  {m}")
        if len(messages) > limit:
            print(f"  ... and {len(messages) - limit:,} more (--max-messages 0 shows all)")

    report("errors", errors)
    report("warnings", warnings)

    # 2. Agreement on words done by more than one annotator.
    batch = {}
    split = {}
    if candidates_path.exists():
        with candidates_path.open(encoding="utf-8") as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                c = dict(zip(header, line.rstrip("\n").split("\t")))
                batch[c["word"]], split[c["word"]] = c["batch"], c["split"]
    done: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        if r.done and not check_row(r)[0]:
            done.setdefault(r.annotator, {})[r.word] = r.pieces
    print("\nAgreement (words both annotators have finished):")
    print(f"  {'pair':<8} {'words':<14} {'words':>6} {'exact':>7} {'F1':>7} {'kappa':>7} {'positions':>10}")
    for x, y in combinations(sorted(done), 2):
        for label, keep in [("all", lambda w: True), ("pilot", lambda w: batch.get(w) == "pilot"),
                            ("after pilot", lambda w: batch.get(w) == "overlap")]:  # fmt: skip
            a = {w: p for w, p in done[x].items() if keep(w)}
            b = {w: p for w, p in done[y].items() if keep(w)}
            s = agreement(x, a, y, b)
            if s.words:
                print(f"  {x + '-' + y:<8} {label:<14} {s.words:>6} {s.exact:>7.3f} {s.f1:>7.3f} {s.kappa:>7.3f} {s.positions:>10,}")

    # 3. Disagreements, and the final files.
    merged = merge((r for r in rows if not check_row(r)[0]), adjudicated)
    out = args.gold_dir / "disagreements.tsv"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("word\tsettled\tannotator\tsurface\tunderlying\tnote\n")  # one row per annotator's version
        for word, versions in merged.disagreements:
            settled = "yes" if word in adjudicated else "no"
            for r in versions:
                f.write(f"{word}\t{settled}\t{r.annotator}\t{r.surface}\t{r.underlying}\t{r.note}\n")
    print(f"\n{len(merged.disagreements):,} disagreements ({len(merged.unresolved):,} not settled) -> {show(out)}")

    if not args.write:
        sys.exit(1 if errors else 0)
    todo = sum(not r.done for r in rows)
    problems = []
    if errors:
        problems.append(f"{len(errors):,} errors")
    if todo:
        problems.append(f"{todo:,} words not done")
    if merged.unresolved:
        problems.append(f"{len(merged.unresolved):,} unsettled disagreements")
    if not split:
        problems.append(f"{show(candidates_path)} is missing, so splits are unknown")
    if problems:
        sys.exit("Not writing gold files: " + ", ".join(problems) + ".")
    for name in ("train", "dev", "test"):
        part = [r for r in merged.rows if split.get(r.word) == name]
        write_sheet(args.gold_dir / f"{name}.tsv", part)
        print(f"wrote {show(args.gold_dir / f'{name}.tsv')}: {len(part):,} words")
    missing = [r.word for r in merged.rows if r.word not in split]
    if missing:
        print(f"note: {len(missing)} words are not in candidates.tsv and went into no split, e.g. {missing[:5]}")


if __name__ == "__main__":
    main()
