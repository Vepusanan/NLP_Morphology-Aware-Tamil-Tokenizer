"""Build data/clean/{train,dev,test}.txt from Tamil Wikipedia.

Usage:
    python scripts/build_corpus.py               # full build
    python scripts/build_corpus.py --max-docs 2000 --out-dir /tmp/sample   # quick test

Steps: download the pinned dataset revision into data/raw/, split documents
90/5/5 with seed 42 (saved to data/splits/ and reused on every later run),
clean each document, drop duplicate sentences across all splits, write one
sentence per line, and print counts.
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from tamiltok.corpus import Deduplicator, clean_document, split_ids

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "wikimedia/wikipedia"
CONFIG = "20231101.ta"
# Pinned dataset commit, so everyone downloads exactly the same files.
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SEED = 42
SPLITS = ("test", "dev", "train")  # dedup order: a sentence stays in the first split it appears in


def download(raw_dir: Path) -> list[Path]:
    snapshot_download(
        REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=f"{CONFIG}/*.parquet",
        local_dir=raw_dir,
    )
    return sorted((raw_dir / CONFIG).glob("*.parquet"))


def read_documents(files: list[Path], max_docs: int | None) -> dict[str, str]:
    docs: dict[str, str] = {}
    for f in files:
        table = pq.read_table(f, columns=["id", "text"])
        for doc_id, text in zip(table["id"].to_pylist(), table["text"].to_pylist()):
            docs[doc_id] = text
            if max_docs and len(docs) >= max_docs:
                return docs
    return docs


def load_or_make_split(path: Path, ids: list[str], save: bool) -> dict[str, list[str]]:
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["revision"], saved["seed"]) != (REVISION, SEED):
            raise SystemExit(f"{path} was made from a different revision or seed; refusing to re-split.")
        print(f"Using saved split {path.relative_to(ROOT)}")
        wanted = set(ids)
        return {name: [i for i in saved[name] if i in wanted] for name in SPLITS}
    split = split_ids(ids, seed=SEED)
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"dataset": REPO_ID, "config": CONFIG, "revision": REVISION, "seed": SEED, **split}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"Saved new split to {path.relative_to(ROOT)}")
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/wikipedia")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--split-file", type=Path, default=ROOT / "data/splits/wikipedia_ta.json")
    parser.add_argument("--max-docs", type=int, help="use only the first N documents (for quick tests)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    files = download(args.raw_dir)
    docs = read_documents(files, args.max_docs)
    print(f"Read {len(docs):,} documents from {len(files)} files")

    # A partial run (--max-docs) must not create the one official split file.
    split = load_or_make_split(args.split_file, list(docs), save=args.max_docs is None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dedup = Deduplicator()
    rows = []
    with Pool(args.workers) as pool:
        for name in SPLITS:
            texts = (docs[i] for i in split[name])
            out = args.out_dir / f"{name}.txt"
            lines = words = chars = 0
            with out.open("w", encoding="utf-8", newline="\n") as f:
                for sentences in pool.imap(clean_document, texts, chunksize=64):
                    for s in dedup.filter(sentences):
                        f.write(s + "\n")
                        lines += 1
                        words += len(s.split())
                        chars += len(s)
            mb = out.stat().st_size / 1e6
            rows.append((name, len(split[name]), lines, words, chars, mb))

    print(f"\nDropped {dedup.dropped:,} duplicate sentences")
    print("Words are split on whitespace; characters are Unicode code points, not visible letters.\n")
    print(f"{'split':<6} {'docs':>9} {'lines':>11} {'words':>12} {'chars':>14} {'MB':>8}")
    for name, n_docs, lines, words, chars, mb in sorted(rows, key=lambda r: ("train", "dev", "test").index(r[0])):
        print(f"{name:<6} {n_docs:>9,} {lines:>11,} {words:>12,} {chars:>14,} {mb:>8.1f}")


if __name__ == "__main__":
    main()
