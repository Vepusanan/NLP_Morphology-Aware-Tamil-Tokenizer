"""Pick candidate words for the gold set and write one annotation sheet per annotator.

Usage:
    python scripts/sample_words.py
    python scripts/sample_words.py --extra data/raw/srilanka/news.txt srilanka 250

Words come from data/clean/train.txt, a third from each frequency band
(frequent, mid, rare; see tamiltok.gold.frequency_bands), sampled uniformly
within the band with seed 42. --extra adds words from another text file, such
as the Sri Lankan Tamil sample, counted inside the --n total.

Writes to data/gold/:
    candidates.tsv          every word: count in train, band, source, split, batch, annotators
    candidates_reserve.tsv  spare words, to replace skipped ones (names, typos) in the same band
    annotate_<name>.tsv     one sheet per annotator, pilot words first

Pilot and overlap words are in every sheet; the rest is divided between the
annotators. Each word also gets its gold split (60/20/20 train/dev/test,
balanced by band and source). It refuses to overwrite sheets that already
contain annotations.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from tamiltok.gold import BANDS, Row, band_of, eligible, frequency_bands, read_sheet, split_stratified, write_sheet
from tamiltok.metrics import count_words, load_word_counts

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=ROOT / "data/clean/train.txt")
    parser.add_argument("--n", type=int, default=3000, help="total words, including --extra ones")
    parser.add_argument("--reserve", type=int, default=300, help="spare words, split across bands")
    parser.add_argument("--pilot", type=int, default=100, help="words every annotator does first")
    parser.add_argument("--overlap", type=int, default=400, help="words every annotator does, pilot included")
    parser.add_argument("--annotators", nargs="+", default=["A", "B"])
    parser.add_argument("--rare-min", type=int, default=2, help="smallest train count for the rare band")
    parser.add_argument("--extra", nargs=3, action="append", default=[], metavar=("TEXT", "SOURCE", "N"),
                        help="also take N words from TEXT, labelled SOURCE (repeatable)")  # fmt: skip
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/gold")
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets if they hold no annotations")
    args = parser.parse_args()

    sheets = {name: args.out_dir / f"annotate_{name}.tsv" for name in args.annotators}
    for path in sheets.values():
        if path.exists():
            done = sum(r.done for r in read_sheet(path))
            if done:
                sys.exit(f"{path} already has {done} annotated words; refusing to overwrite it.")
            if not args.force:
                sys.exit(f"{path} exists; pass --force to overwrite it (it has no annotations).")
    if not 0 < args.pilot <= args.overlap <= args.n:
        parser.error("need 0 < --pilot <= --overlap <= --n")

    rng = random.Random(SEED)
    counts = load_word_counts(args.train)
    bands = frequency_bands(counts, rare_min=args.rare_min)
    frequent = set(bands["frequent"])
    for b in BANDS:
        print(f"{b:<9} {len(bands[b]):>9,} eligible words in train")

    chosen: list[tuple[str, str, str]] = []  # word, band, source
    reserve: list[tuple[str, str, str]] = []
    taken: set[str] = set()
    for text, source, n in args.extra:
        with open(text, encoding="utf-8") as f:
            pool = sorted(w for w in count_words(f) if eligible(w))
        picked = rng.sample(pool, min(int(n), len(pool)))
        chosen += [(w, band_of(w, counts, frequent), source) for w in picked]
        taken.update(picked)
        print(f"{source:<9} {len(picked):>9,} words from {text}")

    n_wiki = args.n - len(chosen)
    for i, b in enumerate(BANDS):
        want = n_wiki // 3 + (i < n_wiki % 3)
        spare = args.reserve // 3 + (i < args.reserve % 3)
        pool = [w for w in bands[b] if w not in taken]
        picked = rng.sample(pool, want + spare)
        chosen += [(w, b, "wiki") for w in picked[:want]]
        reserve += [(w, b, "wiki") for w in picked[want:]]

    rng.shuffle(chosen)  # so sheets don't run band by band
    splits = split_stratified([(b, s) for _, b, s in chosen], rng)
    batches = ["pilot"] * args.pilot + ["overlap"] * (args.overlap - args.pilot) + ["single"] * (len(chosen) - args.overlap)
    owners = []
    for i, batch in enumerate(batches):
        single = args.annotators[(i - args.overlap) % len(args.annotators)]
        owners.append(args.annotators if batch != "single" else [single])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    header = "word\ttrain_count\tfreq_band\tsource\tsplit\tbatch\tannotators\n"
    with (args.out_dir / "candidates.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        for (w, b, s), split, batch, who in zip(chosen, splits, batches, owners):
            f.write(f"{w}\t{counts.get(w, 0)}\t{b}\t{s}\t{split}\t{batch}\t{'+'.join(who)}\n")
    with (args.out_dir / "candidates_reserve.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        for w, b, s in reserve:
            f.write(f"{w}\t{counts.get(w, 0)}\t{b}\t{s}\t\treserve\t\n")
    for name, path in sheets.items():
        rows = [Row(word=w, freq_band=b, source=s, annotator=name)
                for (w, b, s), who in zip(chosen, owners) if name in who]  # fmt: skip
        write_sheet(path, rows)

    print(f"\n{len(chosen):,} words, {len(reserve):,} in reserve")
    print("bands:   ", dict(Counter(b for _, b, _ in chosen)))
    print("splits:  ", dict(Counter(splits)))
    print("batches: ", dict(Counter(batches)))
    for name, path in sheets.items():
        print(f"sheet {name}: {sum(name in who for who in owners):,} words -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


if __name__ == "__main__":
    main()
