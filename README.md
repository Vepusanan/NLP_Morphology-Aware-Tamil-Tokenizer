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

## Train the baseline tokenizers

```bash
python scripts/train_baselines.py      # BPE, Unigram, WordPiece at 8k, 16k, 32k: about 8 minutes
python scripts/compare_pieces.py       # how each one splits 10 Tamil words
```

All nine train on the same fixed sample of 750,000 sentences from `train.txt` (seed 42, about 195 MB), written to `data/clean/train_tokenizer.txt`. The full file would need about 6 GB of memory for Unigram. Models go to `models/baselines/`, which is not in git. Every teammate can rebuild identical models, or share the folder via Drive.

The reference tokenizers `ref-mbert`, `ref-xlmr`, `ref-indicbert2`, `ref-gpt4` and `ref-gpt4o` download on first use (about 30 MB).

## Build the gold set

```bash
python scripts/sample_words.py --annotators A B    # once: 3,000 words, one sheet per annotator
python scripts/validate_gold.py                    # check sheets, measure agreement
python scripts/validate_gold.py --write            # write data/gold/{train,dev,test}.tsv
```

The file format, the surface/underlying rule and the annotation workflow are in [data/gold/README.md](data/gold/README.md).

## Train and compare the segmenters

A segmenter predicts the morpheme boundaries of any word, so the 3,000 gold words can be extended to the whole corpus. Six are built, simplest first: a suffix list, Morfessor (unsupervised, and semi-supervised with gold train), a character CRF, and a BiLSTM-CRF (plain, and pretrained on Morfessor's output).

```bash
python scripts/train_segmenters.py                 # all six into models/segmenters/ (~20 min on a laptop)
python scripts/eval_segmenters.py                  # score on gold dev -> results/segmenters.csv
python scripts/eval_segmenters.py --gold data/gold/test.tsv --final   # once, at the very end
```

The winner is the one with the best boundary F1 on dev. `eval_segmenters.py` also writes a sample of 50 wrong words per segmenter to `results/segmenter_errors_dev.tsv`, with an empty `category` column for the error analysis.

## Train the morphology-aware tokenizers

Each word is cut by a segmenter first; then BPE or Unigram is trained so that no token crosses a cut (every morph is its own pre-token, with ▁ only on a word's first morph).

```bash
python scripts/train_morph.py --segmenters none suffix          # works before any gold exists
python scripts/train_morph.py --segmenters crf bilstm-crf       # after scripts/train_segmenters.py
python scripts/evaluate.py --tokenizer morph-crf-bpe-8k morph-none-bpe-8k bpe-8k
```

`morph-none-*` uses the same pipeline with no segmentation: compare against it to see what segmentation alone adds. Add `-oracle` to a name (`morph-crf-bpe-8k-oracle`) to use the gold segmentation for gold words instead of the segmenter. Training the six for one segmenter takes about 9 minutes on a laptop (BPE about 10 s each, Unigram 2–3 min each, 1.6 GB peak), plus the time to segment 794k distinct words once; the segmented corpus is cached in `data/clean/pretokenized/` (about 250 MB per segmenter).

## Run the intrinsic comparison

```bash
python scripts/run_intrinsic.py --segmenter crf    # every tokenizer on every test set that exists
python scripts/plot_intrinsic.py                   # results/figures/*.png and results/intrinsic_summary.md
python scripts/examples.py morph-crf-bpe-16k bpe-16k   # real words behind a difference
```

The three test sets are the corpus test split (`corpus_test`), the gold test words counted once each (`gold_test`), and the Sri Lankan Tamil sample (`srilanka`, from `data/clean/srilanka_test.txt`). Sets whose files don't exist yet are skipped with a message. Write down what you expect in `results/expectations.md` before plotting.

## Downstream experiments (Step 9)

One tiny BERT (4 layers, hidden size 256, 4 heads; settings in `configs/mlm_tiny.json`) is pretrained per tokenizer with masked language modelling. Each is then fine-tuned on news classification, NER and sentiment with 3 seeds.

```bash
# 1. Smoke test on 1% of the data, all five tokenizers (about 30 min on a laptop CPU)
python scripts/run_downstream.py --segmenter crf --data-fraction 0.01 --seeds 1 --results /tmp/smoke.csv
# 2. Check sequence lengths: the share cut at 256 tokens should be well under 1% for all five
python scripts/pretrain_mlm.py --lengths bpe-16k unigram-16k wordpiece-16k morph-crf-bpe-16k morph-crf-unigram-16k
# 3. Full runs (on a GPU), then the summary
python scripts/run_downstream.py --segmenter crf --out-dir /content/drive/MyDrive/tamiltok/mlm --max-minutes 200
python scripts/summarize_downstream.py        # results/downstream_summary.md, mean ± std, ties marked
```

**On Colab or Kaggle:**
1. Clone the repo and install it.
2. Mount Drive.
3. Set `TAMILTOK_MODELS` to a Drive folder holding `baselines/`, `morph/` and `segmenters/`.
4. Put `train.txt` and `dev.txt` on Drive too, or rebuild them with `scripts/build_corpus.py`.
5. Pass `--train` and `--dev` if the clean data isn't in `data/clean/`.

Checkpoints go to `--out-dir`. When a session ends, run the same command again: it resumes at the same step, with the same data order and the same masks. Finished runs and finished (model, task, seed) rows are skipped. `--max-minutes` stops cleanly before Colab's limit.

If pretraining isn't possible, use `--scratch`: it fine-tunes randomly initialised 2-layer models, once per tokenizer.

## Playground app and Hugging Face Space (Steps 10–11)

```bash
python app/app.py                                   # http://127.0.0.1:7860; TAMILTOK_SEGMENTER=crf to change the segmenter
python scripts/build_space.py --check               # what would be copied, pins, anything missing; writes nothing
python scripts/build_space.py                       # self-contained Space folder in dist/space/ (suffix segmenter)
cd dist/space && python app.py                      # test it exactly as the Space will run it
hf auth login                                       # once, with a write token; never commit or paste the token
hf repos create USER/tamil-tokenizers --type space --sdk gradio --private
hf upload USER/tamil-tokenizers dist/space . --repo-type space
```

The app shows the five 16k tokenizers as rows of token chips, a grey morpheme row from the segmenter, and GPT-4o/GPT-4 token counts.

**What the Space folder contains.** `build_space.py` copies only what the app loads, so the Space needs no `pip install -e .`:

| In `dist/space/` | From |
|---|---|
| `app.py` | `app/app.py` |
| `segmenter.txt` | `--segmenter` (the app reads it) |
| `tamiltok/` | `src/tamiltok/` |
| `models/baselines/` `bpe-16k.model`, `unigram-16k.model`, `wordpiece-16k.json` | `models/baselines/` |
| `models/morph/` `morph-<seg>-bpe-16k.json`, `morph-<seg>-unigram-16k.json` | `models/morph/` |
| `models/segmenters/<seg>.pkl` or `.pt` (none for `suffix`) | `models/segmenters/` |
| `models/reference/tiktoken/` (2 files) | `models/reference/tiktoken/`, checked against tiktoken's sha256 |
| `requirements.txt` | pins from our `requirements.txt` |
| `README.md` | the Space card (`sdk: gradio`, `sdk_version`, `python_version: "3.11"`, `app_file: app.py`, `license`) |

With the suffix segmenter this is 40 files, about 9 MB, so no Git LFS setup is needed: `hf upload` handles the binary files.

- `--segmenter` takes `suffix` (the default), `morfessor`, `morfessor-semi`, `crf`, `bilstm-crf`, `bilstm-crf-silver`, or `none` (the control, which has no morpheme row).
- Keep `suffix` until a segmenter has won on real gold dev, then rebuild with the winner after `train_segmenters.py` and `train_morph.py`.
- The build refuses if any file is missing or a tiktoken file has the wrong hash, since tiktoken would download that file again.
- Only the BiLSTM segmenters add torch, pinned to the CPU-only build.
- Models stay out of git (`models/` and `dist/` are ignored). Rebuild the folder from `models/` whenever they change.

**At run time the Space downloads nothing.** The tiktoken files are bundled and Gradio's usage analytics are off. Checked by running a copy of the folder in a fresh Python 3.11 environment with only its `requirements.txt` installed and the network blocked: all 7 tokenizers loaded and all six examples worked.

**Keep the Space private** until the licences in `data/SOURCES.md` are confirmed. Making it public is a manual step in the Space settings.

## Evaluate a tokenizer

```bash
python scripts/evaluate.py --tokenizer letter --text data/clean/test.txt --gold data/gold/test.tsv
python scripts/evaluate.py --tokenizer bpe-8k unigram-8k wordpiece-8k ref-xlmr    # several at once
```

This appends one row to `results/intrinsic.csv`: fertility (overall, frequent and rare words), compression, and boundary precision, recall and F1 against the gold segmentations. `--gold` is optional until the gold set exists. Run with `--help` to list tokenizer names. `word`, `char` and `letter` are untrained reference points.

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
| `configs/` | Model settings for Step 9 | Yes |
| `results/` | CSV tables and plots | Yes |
| `app/` | Gradio playground (`app.py`); logic in `src/tamiltok/playground.py` | Yes |
| `dist/` | Built Space folder from `scripts/build_space.py` | No |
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
