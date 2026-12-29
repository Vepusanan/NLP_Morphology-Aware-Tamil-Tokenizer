# Gold segmentations

About 3,000 Tamil words, each split into morphemes by hand. This folder is in git: it is our dataset, and the yardstick for boundary F1.

## Surface and underlying segmentation

Each word has two segmentations:

| word | surface (scored) | underlying (not scored) |
|---|---|---|
| வீடுகள் | வீடு\|கள் | வீடு+கள் |
| வீடுகளில் | வீடு\|கள\|ில் | வீடு+கள்+இல் |
| படித்தார்கள் | படி\|த்த\|ார்\|கள் | படி+த்த்+ஆர்+கள் |

The **underlying** column is how a grammar writes the morphemes. The **surface** column cuts the word exactly as it is written, so that its pieces, joined, give back the word. A tokenizer can only cut the string it is given, so it is scored on the surface column.

Why the surface piece is ில் and not இல்: the locative ending is இல். When it follows கள், the pulli (்) on ள disappears and the vowel இ is written as its vowel sign ி on ள: ள் + இ = ளி. So the written word has no இ in it at all. In code points, வீடுகளில் is வ ீ ட ு க ள ி ல ். The morpheme boundary falls between ள and ி, inside the written letter ளி: வ ீ ட ு | க ள | ி ல ். The pieces வீடு + கள் + இல் would join to வீடுகள்இல், which is not the word.

## Files

| file | what | who writes it |
|---|---|---|
| `candidates.tsv` | the 3,000 sampled words: count in train, frequency band, source, gold split, batch, annotators | `scripts/sample_words.py` |
| `candidates_reserve.tsv` | spare words per band, to replace skipped ones | `scripts/sample_words.py` |
| `annotate_<name>.tsv` | one sheet per annotator | the sampler creates it, the annotator fills it |
| `disagreements.tsv` | every overlap word where the annotators differ | `scripts/validate_gold.py` |
| `adjudicated.tsv` | the settled answer for each disagreement (same columns as a sheet) | you, together |
| `train.tsv`, `dev.tsv`, `test.tsv` | the final gold set, 60/20/20 | `scripts/validate_gold.py --write` |

Tokenizers are scored on `test.tsv` only. The segmenter learns from `train.tsv`, and you tune on `dev.tsv`.

## Sheet format

UTF-8, tab-separated, one word per row, with this header:

```
word	surface	underlying	freq_band	source	annotator	note
வீடுகளில்	வீடு|கள|ில்	வீடு+கள்+இல்	frequent	wiki	A
```

- **surface:** pieces separated by `|`, which must join back into the word exactly. A cut may fall inside a written letter (கள|ில்), but never between a consonant and its pulli (no piece may start with ்).
- **underlying:** morphemes separated by `+`, written as the grammar has them.
- **note:** anything you are unsure about. Unsure cases get a note, not a guess.
- An unsegmented word, such as a name, has the whole word as its single surface piece.
- Leave the other columns as the sampler wrote them. Both segmentation columns are NFC-normalized when read, so it doesn't matter how your keyboard stores letters.

## Workflow

1. `python scripts/sample_words.py --annotators A B` writes the candidates and the sheets. Use your initials for A and B. Add the Sri Lankan sample with `--extra PATH srilanka 250` once it exists. Run this once: the split and the batches are fixed from then on. It refuses to overwrite a sheet that has annotations.
2. **Pilot:** both annotators do the first 100 words in their sheets (the same words in the same order). Run `python scripts/validate_gold.py`, compare, argue, and fix the guidelines.
3. **Overlap:** the next 300 words are also in both sheets. After them, each sheet has its own 1,300 words.
4. Run `python scripts/validate_gold.py` as often as you like. It reports errors with file and line, progress, and agreement: exact match, boundary F1 (with `metrics.py`) and Cohen's kappa. Kappa counts every gap between code points where a cut is possible, which is every gap except before ். Agreement is reported for the pilot and for the overlap after it. Report the second one: it reflects the final guidelines.
5. Settle each word in `disagreements.tsv` together, and write the answer to `adjudicated.tsv`.
6. `python scripts/validate_gold.py --write` writes `train.tsv`, `dev.tsv` and `test.tsv`. It refuses while any row has an error, any word is unfinished, or any disagreement is unsettled.

If a word should be skipped (a typo, or not Tamil), replace it in both its sheet and `candidates.tsv` with the next unused word of the same band from `candidates_reserve.tsv`, and copy that word's split.
