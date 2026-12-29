# Baseline tokenizers on 10 Tamil words

Made with `python scripts/compare_pieces.py --tokenizer bpe-8k bpe-32k unigram-8k unigram-32k wordpiece-8k wordpiece-32k ref-xlmr ref-gpt4o`. Pieces are joined with `|`. The "guide" column is a rough morpheme analysis to check against a grammar, not gold.

| word | meaning | guide | bpe-8k | bpe-32k | unigram-8k | unigram-32k | wordpiece-8k | wordpiece-32k | ref-xlmr | ref-gpt4o |
|---|---|---|---|---|---|---|---|---|---|---|
| வீடுகள் | houses | வீடு + கள் (plural) | வீ|டுகள் | வீடுகள் | வீடு|கள் | வீடுகள் | வீ|டுகள் | வீடுகள் | வீடு|கள் | வ|ீ|ட|ுகள் |
| வீடுகளில் | in the houses | வீடு + கள் + இல் (locative) | வீ|டுகளில் | வீடுகளில் | வீடு|களில் | வீடுகளில் | வீ|டுகளில் | வீடுகளில் | வீடு|களில் | வ|ீ|ட|ுகளில் |
| மரங்கள் | trees | மரம் + கள் (ம் becomes ங்) | மர|ங்கள் | மரங்கள் | மர|ங்கள் | மரங்கள் | மர|ங்கள் | மரங்கள் | மர|ங்கள் | ம|ர|ங்கள் |
| பள்ளிக்கு | to school | பள்ளி + க்கு (dative) | பள்ளி|க்கு | பள்ளிக்கு | பள்ளி|க்கு | பள்ளிக்கு | பள்ளி|க்கு | பள்ளிக்கு | பள்ளி|க்கு | ப|ள்ள|ிக்கு |
| குழந்தைகளுக்கு | to the children | குழந்தை + கள் + உக்கு (dative) | குழந்த|ைகளுக்கு | குழந்தைகளுக்கு | குழந்தை|களுக்கு | குழந்தைகளுக்கு | குழந்தை|க|ளுக்கு | குழந்தைகளுக்கு | குழந்தை|களுக்கு | க|ுழ|ந்த|ைகள|ுக்கு |
| அரசாங்கத்தின் | of the government | அரசாங்கம் + அத்து + இன் (genitive) | அரசாங்க|த்தின் | அரசாங்கத்தின் | அரசாங்க|த்தின் | அரசாங்க|த்தின் | அரசாங்க|த்தின் | அரசாங்கத்தின் | அரசாங்க|த்தின் | அ|ர|ச|ாங்க|த்தின் |
| படித்தான் | he studied | படி + த்த் (past) + ஆன் (he) | ப|டித்த|ான் | படித்த|ான் | படி|த்தான் | படி|த்தான் | படி|த்தான் | படித்த|ான் | படித்த|ான் | ப|ட|ித்த|ான் |
| போகிறேன் | I am going | போ + கிறு (present) + ஏன் (I) | போக|ிற|ேன் | போக|ிறேன் | போ|கிற|ேன் | போ|கிறேன் | போக|ிற|ேன் | போக|ிறேன் | போ|கிறேன் | ப|ோக|ிற|ேன் |
| வந்தார்கள் | they came | வா/வந் + த் (past) + ஆர் + கள் | வந்த|ார்கள் | வந்தார்கள் | வந்தார்|கள் | வந்தார்|கள் | வந்தார்|க|ள் | வந்தார்கள் | வந்தார்|கள் | வ|ந்த|ார்கள் |
| சொல்லப்பட்டது | it was said | சொல் + ல + ப்படு (passive) + ட்ட் + அது | சொல்ல|ப்பட்டது | சொல்ல|ப்பட்டது | சொல்ல|ப்பட்டது | சொல்ல|ப்பட்டது | சொல்ல|ப்பட்டது | சொல்லப்பட்ட|து | சொல்ல|ப்பட்டது | ச|ொ|ல்ல|ப்பட்டது |

## What we noticed (draft notes for the error analysis)

1. **Frequent pieces that happen to be real suffixes, especially at 8k.** `கள்` (plural), `க்கு` (dative), `ப்பட்டது` (passive + past + "it") and `த்தின்` (oblique + genitive) appear as single pieces. Most of these are *several* morphemes fused into one piece: `களில்` is plural + locative, `களுக்கு` plural + dative, `ப்பட்டது` passive + past + person. This is the "களி" effect the project predicts: the pieces are frequent strings, and only sometimes morphemes.

2. **Bigger vocabularies memorize whole inflected forms.** At 32k, BPE and WordPiece keep வீடுகள், வீடுகளில், குழந்தைகளுக்கு and வந்தார்கள் whole. That lowers fertility, but no structure is shared between வீடு, வீடுகள் and வீடுகளில்: each is a separate token. This is the gameable side of fertility from Step 3.

3. **Unigram-8k is the most morphological of the nine.** வீடு|கள், குழந்தை|களுக்கு, போ|கிற|ேன், படி|த்தான், வந்தார்|கள். BPE-8k gets the stem wrong where Unigram gets it right: வீ|டுகள் vs வீடு|கள், குழந்த|ைகளுக்கு vs குழந்தை|களுக்கு.

4. **Cuts inside a written letter.** Some cuts fall between a consonant and its vowel sign: போக|ிற|ேன் (BPE), படித்த|ான் (BPE-32k, XLM-R). படித்த|ான் matches the morphology (the person ending ஆன் shows up as the vowel sign ா plus ன்). போக|ிற|ேன் does not (க belongs to the tense marker கிற). A tokenizer that only cuts between letters could produce neither.

5. **Sandhi moves the boundary.** மரம் + கள் is written மரங்கள். Every tokenizer cuts மர|ங்கள், so the changed final letter goes with the suffix. Whether gold puts the cut at மரங்|கள் (surface stem) or treats ங்கள் as an allomorph is a Step 5 decision, and it changes these tokenizers' scores.

6. **WordPiece-8k breaks the plural apart**: வந்தார்|க|ள், குழந்தை|க|ளுக்கு. See note 8: half its vocabulary is single characters, so it has too few pieces left for even `##கள்`.

7. **Pretrained tokenizers.** GPT-4o splits nearly every letter (வ|ீ|ட|ுகள்), and GPT-4 (cl100k) needs 11.7 tokens per Tamil word on average, cutting inside characters. XLM-R's splits look like Unigram-8k's. IndicBERT v2 is the only pretrained tokenizer close to our 16k–32k baselines.

8. **Fairness problem: vocabulary spent on single characters.** With `character_coverage=1.0`, every character in the training text gets a piece, including about 2,350 non-Tamil characters (Chinese, Japanese, symbols) from Wikipedia. Unigram-8k spends 2,448 of 8,000 entries on single characters, plus 256 byte pieces. WordPiece-8k spends 4,077 of 8,000 (51%), because it stores most characters twice (`x` and `##x`). At 8k the baselines therefore have different amounts of room for real subwords, which is part of why WordPiece-8k scores worst.
