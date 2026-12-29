# Morphology-Aware Tamil Tokenizer

A four-person NLP project: build a Tamil tokenizer that respects morpheme boundaries and compare it with standard baselines. The importable package is `tamiltok`.

## Commands

- Install: `pip install -r requirements.txt && pip install -e .` (Python 3.11, inside `.venv`)
- Test: `pytest`
- Evaluate: `python scripts/evaluate.py --tokenizer NAME --text data/clean/test.txt --gold data/gold/test.tsv` (appends to `results/intrinsic.csv`)
- Train baselines: `python scripts/train_baselines.py`; compare splits: `python scripts/compare_pieces.py`
- Gold set: `python scripts/sample_words.py` (once), then `python scripts/validate_gold.py [--write]`; workflow in `data/gold/README.md`
- Segmenters: `python scripts/train_segmenters.py [--only crf]`, then `python scripts/eval_segmenters.py` (gold dev, appends to `results/segmenters.csv`)
- Morphology-aware tokenizers: `python scripts/train_morph.py --segmenters none suffix crf` (BPE and Unigram at 8k/16k/32k into `models/morph/`; names `morph-<segmenter>-<algorithm>-<size>`, `-oracle` for gold segmentation)
- Intrinsic comparison: `python scripts/run_intrinsic.py [--segmenter crf]` (every tokenizer × corpus_test, gold_test, srilanka), then `python scripts/plot_intrinsic.py` (figures in `results/figures/`, table in `results/intrinsic_summary.md`); examples for a surprise: `python scripts/examples.py A B [--fertility]`
- Downstream: `python scripts/run_downstream.py --segmenter crf [--data-fraction 0.01 --seeds 1]` (pretrain + fine-tune all five 16k tokenizers; resumable), or `scripts/pretrain_mlm.py` / `scripts/finetune.py` one at a time; summary with `scripts/summarize_downstream.py`
- App: `python app/app.py` (`TAMILTOK_SEGMENTER=crf`); Space folder: `python scripts/build_space.py [--check] [--segmenter suffix]` (into `dist/space/`), then `hf repos create USER/NAME --type space --sdk gradio --private` and `hf upload USER/NAME dist/space . --repo-type space`
- Build corpus: `python scripts/build_corpus.py` (add `--max-docs 2000 --out-dir /tmp/sample` for a quick run)
- Regenerate pins after changing dependencies in `pyproject.toml`: `uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 -o requirements.txt`

## Rules

- All logic lives in `src/tamiltok/`. Scripts, notebooks and the app import it and stay thin.
- Clean text only through `src/tamiltok/normalize.py`. Don't write a second cleaning function elsewhere.
- Never edit files in `data/raw/`. Everything in `data/clean/` must be rebuildable from it.
- `data/gold/` is hand-made. Don't change or generate gold segmentations unless asked, and never overwrite an annotation sheet.
- Gold is scored on the surface column: pieces separated by `|` that join back into the word exactly. The underlying column (`+`) is not scored.
- Never re-run `scripts/sample_words.py` once annotation has started: it fixes the words, their gold split and the pilot/overlap batches.
- Never train or tune on the test split. Never re-split: the document split in `data/splits/` is fixed.
- Every tokenizer trains on the same text: `data/clean/train_tokenizer.txt`, a fixed 750k-sentence sample of `train.txt` made by `scripts/train_baselines.py`. A new tokenizer (including the morphology-aware one) must use the same file and vocabulary sizes.
- Never add a normalizer, lowercasing, NFD/NFKD or accent stripping to a tokenizer: Tamil vowel signs are combining marks and would be deleted silently.
- Hugging Face's WordPieceTrainer picks merges by frequency like BPE, not by WordPiece's likelihood score. Describe it that way in the report.
- The Sri Lankan Tamil sample is for testing only; never train on it.
- Score every tokenizer with `src/tamiltok/metrics.py` through `scripts/evaluate.py`. Don't change a metric to suit one tokenizer; a metric change means re-running every row.
- A segmenter subclasses `tamiltok.segmenter.base.Segmenter` (`segment(word) -> list[str]`, pieces that join back to the word, never a piece starting with ்) and is listed in `segmenter.NAMES`. Segmenters train on gold train only; pick the winner on gold dev; score gold test once, at the end (`eval_segmenters.py --final`).
- The morphology-aware tokenizer (`morph_tokenizer.py`) makes each morph its own HF pre-token, ▁ only on a word's first morph, plus 256 byte tokens, so `decode(encode(text)) == text`. Its `tokenizer.json` has a placeholder pre-tokenizer: always load it with `MorphTokenizer.load` and its segmenter. `morph-none-*` (no segmentation, same HF pipeline) is the control to compare against, as well as the SentencePiece baselines.
- Downstream runs differ only in the tokenizer: same `configs/mlm_tiny.json`, same sentences, same seed, same max_length (256) for all. Don't tune anything per tokenizer. Report the length check (`pretrain_mlm.py --lengths`) and mean ± std over 3 seeds; gaps smaller than the std are ties. Smoke-test on `--data-fraction 0.01` before full runs.
- A tokenizer is anything with `tokenize(word) -> list[str]` (bytes for byte-level ones), registered by name in `src/tamiltok/registry.py`.
- Write result tables to `results/` as CSV. `results/intrinsic.csv` has a `test_set` column (corpus_test, gold_test, srilanka); figures use the latest row per tokenizer and test set. Fill in `results/expectations.md` before plotting real results. Report numbers come from those files; never type them in by hand.
- Read and write text with `encoding="utf-8"` explicitly, since Windows may default to something else.
- One Tamil letter can be several Unicode code points, so `len(text)` is not a letter count. State which unit a metric uses.
- The app loads models through `registry` only; a model that fails to load shows as an unavailable row and doesn't crash the app. The Space ships only the files `space.needed_models` lists, with pins taken from `requirements.txt`; torch only for the BiLSTM segmenters, CPU build. The Space stays on the suffix segmenter until one wins on real gold dev, and stays private until the licences in `data/SOURCES.md` are confirmed: never make it public from a script.
- Code must run on Colab/Kaggle as well as laptops: no absolute paths, and no assumption that a GPU exists.

## Git

- `main` always runs. Work on a branch (`feat/eval-script`) and open a pull request.
- Commit messages say what changed and why.
- Don't commit raw or clean data, trained models, or other large files.

## Status

- Done: `normalize.py` (normalize, tamil_ratio), `corpus.py` (cleaning, sentence split, document split, dedup), `scripts/build_corpus.py` for Tamil Wikipedia, `metrics.py` and `scripts/evaluate.py`, `registry.py` (word, char, letter, the nine baselines, five pretrained reference tokenizers), `train_baselines.py`, `gold.py` with `scripts/sample_words.py` and `scripts/validate_gold.py`, `segmenter/` (suffix list, Morfessor and semi-supervised Morfessor, CRF, BiLSTM-CRF with optional silver pretraining) with `scripts/train_segmenters.py` and `scripts/eval_segmenters.py`, `morph_tokenizer.py` and `train_morph.py` with `scripts/train_morph.py`, `report.py` and `analysis.py` with `scripts/run_intrinsic.py`, `scripts/plot_intrinsic.py` and `scripts/examples.py`, `downstream/` (word encoder, MLM collator and resumable pretraining, tasks, fine-tuning with NER alignment, results) with `scripts/pretrain_mlm.py`, `finetune.py`, `run_downstream.py` and `summarize_downstream.py`, `playground.py` with `app/app.py`, and `space.py` with `scripts/build_space.py`.
- Not yet: web text source, Sri Lankan Tamil test sample, a native-speaker check of the app's Sri Lankan example sentences, a phone test of the Space, the Space licence and tiktoken terms, near-duplicate removal, the gold annotations themselves and the annotation guidelines, so no segmenter has been trained on real gold yet. 
