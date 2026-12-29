"""Pretrained tokenizers we did not train, used only as reference points.

Their fertility on Tamil shows why the problem matters. They are not used to
train anything. Revisions are pinned so the numbers don't drift.
"""

import os
from pathlib import Path

# name -> (Hugging Face model id, pinned revision)
HF_REFERENCES = {
    "ref-mbert": ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    "ref-xlmr": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "ref-indicbert2": ("ai4bharat/IndicBERTv2-MLM-only", "8598f13fe52443bc3fc054fcd665944560145b5c"),
}
# name -> tiktoken encoding
TIKTOKEN_REFERENCES = {
    "ref-gpt4": "cl100k_base",  # GPT-4 and GPT-3.5
    "ref-gpt4o": "o200k_base",  # GPT-4o
}


class HFPretrainedTokenizer:
    """A tokenizer from the Hugging Face Hub. Only the tokenizer files are downloaded."""

    def __init__(self, model_id: str, revision: str, cache_dir: Path) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(cache_dir))
        self.vocab_size = len(self._tok)

    def tokenize(self, word: str) -> list[str]:
        return self._tok.tokenize(word)


class TiktokenTokenizer:
    """An OpenAI byte-level BPE tokenizer. Pieces are bytes, since a piece can end mid-character."""

    def __init__(self, encoding: str, cache_dir: Path) -> None:
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache_dir))
        import tiktoken

        self._enc = tiktoken.get_encoding(encoding)
        self.vocab_size = self._enc.n_vocab

    def tokenize(self, word: str) -> list[bytes]:
        return [self._enc.decode_single_token_bytes(t) for t in self._enc.encode(word)]
