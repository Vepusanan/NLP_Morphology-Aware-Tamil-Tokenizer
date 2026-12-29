# Data sources

One row per source. Dataset names, licences and access rules change, so check each source on the day you download it and record what you found.

| Source | Use | Licence | Downloaded | Raw size | Clean size |
|---|---|---|---|---|---|
| Tamil Wikipedia | train / dev / test | CC BY-SA (see below) | 2026-12-29 | 266 MB parquet, 160,651 articles | see below |
| Web text (CC-100, OSCAR, CulturaX or IndicCorp) | not yet chosen | | | | |
| Sri Lankan Tamil sample | test only, never train | | | | |
| IndicGLUE iNLTK headlines, Tamil | Step 9 news classification | not stated on the card ("other"); verify | on first use | 5,346 / 669 / 669 | |
| WikiANN, Tamil | Step 9 NER | not stated on the card ("unknown"); verify | on first use | 15,000 / 1,000 / 1,000 | |
| IndicSentiment, Tamil | Step 9 sentiment | not stated on the card; verify | on first use | 156 + 1,000 | |

## Tamil Wikipedia

- Dataset: [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), config `20231101.ta` (the dump of 1 November 2023).
- Revision: `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, pinned in `scripts/build_corpus.py`.
- Files: `20231101.ta/train-00000-of-00002.parquet` (146,422,662 bytes), `train-00001-of-00002.parquet` (119,229,358 bytes).
- Licence: the dataset card lists CC BY-SA 3.0 and GFDL. Wikipedia moved new text to CC BY-SA 4.0 in June 2023. Either way: credit Wikipedia, and share derived *text* under the same licence. Trained models are a grey area; mention the source in the report.
- Rebuild: `python scripts/build_corpus.py`. Raw files go to `data/raw/wikipedia/`. The document split is saved in `data/splits/wikipedia_ta.json` and reused on every run.

## Downstream task data (Step 9)

Downloaded from the Hugging Face Hub on first use into the Hugging Face cache (not `data/raw/`), at the revisions pinned in `src/tamiltok/downstream/tasks.py`. Checked on 2026-12-29: all three exist and are not gated, but **none of the dataset cards states a licence clearly**. Check the original papers or repositories before publishing results or redistributing data, and record what you find here.

- **News:** [`ai4bharat/indic_glue`](https://huggingface.co/datasets/ai4bharat/indic_glue), config `inltkh.ta` (iNLTK headlines), revision `6dcbebd49d6b12965d433bffcd07e9a786211703`. Only the label values 1, 5 and 6 occur for Tamil; they are renumbered 0–2.
- **NER:** [`unimelb-nlp/wikiann`](https://huggingface.co/datasets/unimelb-nlp/wikiann), config `ta`, revision `f0a3be6dc5564c0cc4150bb660144800a1f539d4`. Built from Wikipedia, so its sentences may overlap the pretraining text. This holds equally for every tokenizer, but say so in the report.
- **Sentiment:** [`ai4bharat/IndicSentiment`](https://huggingface.co/datasets/ai4bharat/IndicSentiment), files `data/validation/ta.json` and `data/test/ta.json`, revision `dc8f3f66886531c6897fedffca1e938a68fc5013`. There is no training split, so the 1,154 labelled rows (2 unlabelled dropped) are pooled and split 70/15/15, stratified, seed 42. The scores are not comparable to papers that use the official split.
- **Not used:** Naamapadam (`ai4bharat/naamapadam`, CC0) is distributed as a zip without a standard loader; WikiANN was simpler. Swap it in if WikiANN's noise becomes a problem.

## Playground Space (Step 10)

The Space built by `scripts/build_space.py` redistributes our trained tokenizers, which are derived from Tamil Wikipedia (see above). Its card credits Wikipedia and uses the `cc-by-sa-4.0` tag as the cautious choice; the team should confirm that before making the Space public. It also ships the two tiktoken encoding files (OpenAI's `cl100k_base` and `o200k_base`, as the `tiktoken` package downloads them; the package is MIT-licensed, but check the files' own terms before going public) so the Space needs no download at start-up.
