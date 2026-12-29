# Morphology-Aware Tamil Tokenizer

A four-person NLP project: build a Tamil tokenizer that respects morpheme boundaries and compare it with standard baselines. The importable package is `tamiltok`.

## Commands

- Install: `pip install -r requirements.txt && pip install -e .` (Python 3.11, inside `.venv`)
- Test: `pytest`
- Evaluate: `python scripts/evaluate.py --tokenizer NAME --text data/clean/test.txt --gold data/gold/test.tsv` (appends to `results/intrinsic.csv`)
- Build corpus: `python scripts/build_corpus.py` (add `--max-docs 2000 --out-dir /tmp/sample` for a quick run)
- Regenerate pins after changing dependencies in `pyproject.toml`: `uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 -o requirements.txt`

## Rules

- All logic lives in `src/tamiltok/`. Scripts, notebooks and the app import it and stay thin.
- Clean text only through `src/tamiltok/normalize.py`. Don't write a second cleaning function elsewhere.
- Never edit files in `data/raw/`. Everything in `data/clean/` must be rebuildable from it.
- `data/gold/` is hand-made. Don't change or generate gold segmentations unless asked.
- Never train or tune on the test split. Never re-split: the document split in `data/splits/` is fixed.
- Every tokenizer trains on the same `data/clean/train.txt`.
- The Sri Lankan Tamil sample is for testing only; never train on it.
- Score every tokenizer with `src/tamiltok/metrics.py` through `scripts/evaluate.py`. Don't change a metric to suit one tokenizer; a metric change means re-running every row.
- A tokenizer is anything with `tokenize(word) -> list[str]` (bytes for byte-level ones), registered by name in `src/tamiltok/registry.py`.
- Write result tables to `results/` as CSV. Report numbers come from those files; never type them in by hand.
- Read and write text with `encoding="utf-8"` explicitly, since Windows may default to something else.
- One Tamil letter can be several Unicode code points, so `len(text)` is not a letter count. State which unit a metric uses.
- Code must run on Colab/Kaggle as well as laptops: no absolute paths, and no assumption that a GPU exists.

## Git

- `main` always runs. Work on a branch (`feat/eval-script`) and open a pull request.
- Commit messages say what changed and why.
- Don't commit raw or clean data, trained models, or other large files.

## Status

- Done: `normalize.py` (normalize, tamil_ratio), `corpus.py` (cleaning, sentence split, document split, dedup), `scripts/build_corpus.py` for Tamil Wikipedia, `metrics.py` and `scripts/evaluate.py`, `registry.py` with reference tokenizers (word, char, letter).
- Not yet: web text source, Sri Lankan Tamil test sample, near-duplicate removal, gold set (`data/gold/test.tsv`). Other modules are still docstrings only.
