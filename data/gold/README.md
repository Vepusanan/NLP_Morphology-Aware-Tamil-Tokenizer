# Gold segmentations

Hand-segmented words, used to score boundary precision, recall and F1 (`scripts/evaluate.py --gold`). This folder is in git: it is our dataset.

## File format

UTF-8, tab-separated, one word per line:

```
word	segmentation
வீடுகள்	வீடு கள்
மரங்கள்	மரங் கள்
படித்தான்	படி த்த ான்
```

- The first column is the word as it appears in text. The second gives its morphemes, separated by single spaces.
- The morphemes must join back into the word exactly (surface segmentation). For example, மரம் + கள் is written as it appears, மரங் கள். The script refuses a file where a line doesn't join, and names the line.
- A cut may fall inside a written letter, as in படி த்த ான், where the past marker த்த meets the ஆன் ending. Cuts are counted in code points, so this is allowed and scored.
- Lines starting with `#` are comments. A first line `word<TAB>segmentation` is skipped. Extra columns after the second are ignored, so you can add notes.
- Both columns are NFC-normalized when read, so it doesn't matter how your keyboard stores letters.
