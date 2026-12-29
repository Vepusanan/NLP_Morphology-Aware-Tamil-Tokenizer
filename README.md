# Morphology-Aware Tamil Tokenizer

A tokenizer for Tamil that uses word structure (morphology), compared against standard baselines.

## Setup

You need Python 3.11. Check with `python3.11 --version`.

```bash
git clone https://github.com/Vepusanan/NLP_Morphology-Aware-Tamil-Tokenizer.git
cd NLP_Morphology-Aware-Tamil-Tokenizer
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact pinned versions
pip install -e .                   # our own code, in editable mode
```

Check that it works:

```bash
python -c "import tamiltok"
pytest
```

On Windows, create the environment with `py -3.11 -m venv .venv`.

## Build the corpus

```bash
python scripts/build_corpus.py
```

This downloads Tamil Wikipedia (266 MB) into `data/raw/`, cleans it, and writes `data/clean/train.txt`, `dev.txt` and `test.txt`, one sentence per line. Documents are split 90/5/5 with seed 42. The split is saved in `data/splits/wikipedia_ta.json`, which is in git, so everyone gets the same split. Sources and licences are in [data/SOURCES.md](data/SOURCES.md).

For a quick test, add `--max-docs 2000 --out-dir /tmp/sample`.

## Evaluate a tokenizer

```bash
python scripts/evaluate.py --tokenizer letter --text data/clean/test.txt --gold data/gold/test.tsv
```

This appends one row to `results/intrinsic.csv`: fertility (overall, frequent and rare words), compression, and boundary precision, recall and F1 against the gold segmentations. `--gold` is optional until the gold set exists; the format is in [data/gold/README.md](data/gold/README.md). Run with `--help` to list tokenizer names. `word`, `char` and `letter` are untrained reference points.

## Layout

| Path | Contents | In git? |
|---|---|---|
| `data/raw/` | Downloads exactly as fetched; never edited | No |
| `data/clean/` | Normalized `train.txt`, `dev.txt`, `test.txt` | No |
| `data/gold/` | Hand-segmented words: our dataset | Yes |
| `data/splits/` | Which document is in train, dev or test | Yes |
| `src/tamiltok/` | All project logic | Yes |
| `scripts/` | Thin command-line wrappers around `src/` | Yes |
| `models/` | Trained tokenizers; share via Drive or HF Hub | No |
| `results/` | CSV tables and plots | Yes |
| `app/` | Gradio demo | Yes |
| `tests/` | Tests | Yes |

## Working together

- `main` always runs. Work on a branch such as `feat/eval-script` and open a pull request.
- Commit messages say what changed and why: "Add fertility metric; counts words by whitespace".
- Never commit large files.

## Changing dependencies

`pyproject.toml` lists the packages we use directly. `requirements.txt` pins exact versions of those and everything they depend on. Don't edit it by hand: change `pyproject.toml`, then regenerate it with [uv](https://docs.astral.sh/uv/):

```bash
uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 -o requirements.txt
```

Commit both files together.
