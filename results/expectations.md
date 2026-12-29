# What we expect, before plotting the intrinsic comparison

Fill this in and commit it **before** running `scripts/plot_intrinsic.py` on the
real results, so the report can say honestly what surprised us. Afterwards,
explain every surprise with real tokenized examples (`scripts/examples.py`).

Date written:
Written by:
Segmenter used for the morph-aware tokenizers (dev winner):

## 1. Fertility against vocabulary size

Does the morph-aware line sit lower than the SentencePiece baseline at every
size, only at small sizes, or higher everywhere? By roughly how much?

- Expected:
- Seen:
- Explanation, with examples:

## 2. Boundary F1 against gold

How much higher should morph-aware be? How close to the oracle?

- Expected:
- Seen:
- Explanation, with examples:

## 3. Rare words

Does the gap between methods grow on rare words, for fertility and for boundary F1?

- Expected:
- Seen:
- Explanation, with examples:

## 4. Sri Lankan Tamil

Do all tokenizers get worse by the same amount? Which ones suffer most, and why?

- Expected:
- Seen:
- Explanation, with examples:

## 5. Anything else

The reference tokenizers (mBERT, XLM-R, IndicBERT v2, GPT-4, GPT-4o), the
no-segmentation control against the SentencePiece baselines, WordPiece.

- Expected:
- Seen:
- Explanation, with examples:
