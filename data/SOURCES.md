# Data sources

One row per source. Dataset names, licences and access rules change, so check each source on the day you download it and record what you found.

| Source | Use | Licence | Downloaded | Raw size | Clean size |
|---|---|---|---|---|---|
| Tamil Wikipedia | train / dev / test | CC BY-SA (see below) | 2026-12-29 | 266 MB parquet, 160,651 articles | see below |
| Web text (CC-100, OSCAR, CulturaX or IndicCorp) | not yet chosen | | | | |
| Sri Lankan Tamil sample | test only, never train | | | | |

## Tamil Wikipedia

- Dataset: [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), config `20231101.ta` (the dump of 1 November 2023).
- Revision: `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, pinned in `scripts/build_corpus.py`.
- Files: `20231101.ta/train-00000-of-00002.parquet` (146,422,662 bytes), `train-00001-of-00002.parquet` (119,229,358 bytes).
- Licence: the dataset card lists CC BY-SA 3.0 and GFDL. Wikipedia moved new text to CC BY-SA 4.0 in June 2023. Either way: credit Wikipedia, and share derived *text* under the same licence. Trained models are a grey area; mention the source in the report.
- Rebuild: `python scripts/build_corpus.py`. Raw files go to `data/raw/wikipedia/`. The document split is saved in `data/splits/wikipedia_ta.json` and reused on every run.
