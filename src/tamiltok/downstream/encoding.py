"""Turn text into model inputs with any of our tokenizers, word by word.

Every sentence is split on whitespace and each word is encoded on its own
(cached, since Tamil repeats word forms a lot). For all five tokenizers this
gives the same ids as encoding the whole sentence, because none of them
lets a token cross a space. It also tells us which word every token came
from, which NER label alignment and the "limit by words" check need.

Special tokens. A BERT needs [CLS], [SEP], [PAD] and [MASK]:
- WordPiece has all four ([CLS] [SEP] [PAD] [MASK]).
- The SentencePiece and morph-aware tokenizers have <s>, </s> and <pad>,
  used as [CLS], [SEP] and [PAD], but no mask token. One id is added after
  the vocabulary for [MASK], so their embedding table has one extra row.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from tamiltok import registry


@dataclass(frozen=True)
class Specials:
    pad: int
    cls: int
    sep: int
    mask: int
    unk: int


class WordEncoder:
    def __init__(self, tokenizer_name: str):
        self.name = tokenizer_name
        self.tok = registry.load(tokenizer_name)
        if not hasattr(self.tok, "ids") or not hasattr(self.tok, "token_id"):
            raise ValueError(f"{tokenizer_name} can't produce ids; use a baseline or morph-aware tokenizer")
        self.vocab_size: int = self.tok.vocab_size
        names = [("[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"), ("<pad>", "<s>", "</s>", None, "<unk>")]
        for pad, cls, sep, mask, unk in names:
            ids = [self.tok.token_id(t) if t else None for t in (pad, cls, sep, mask, unk)]
            if ids[0] is not None and ids[1] is not None:
                break
        else:
            raise ValueError(f"{tokenizer_name} has neither [PAD]/[CLS] nor <pad>/<s>")
        mask_id = ids[3] if ids[3] is not None else self.vocab_size  # one extra id after the vocabulary
        self.specials = Specials(pad=ids[0], cls=ids[1], sep=ids[2], mask=mask_id, unk=ids[4])
        self.n_embeddings = max(self.vocab_size, mask_id + 1)
        self.special_ids = frozenset({ids[0], ids[1], ids[2], mask_id, ids[4]} - {None})
        self._cache: dict[str, tuple[int, ...]] = {}

    def word(self, word: str) -> tuple[int, ...]:
        ids = self._cache.get(word)
        if ids is None:
            ids = tuple(self.tok.ids(word)) or (self.specials.unk,)  # never zero tokens for a word
            self._cache[word] = ids
        return ids

    def words(self, words: Sequence[str]) -> tuple[list[int], list[int]]:
        """Ids of a word sequence and, for each id, the index of the word it came from."""
        ids: list[int] = []
        word_index: list[int] = []
        for i, w in enumerate(words):
            piece = self.word(w)
            ids.extend(piece)
            word_index.extend([i] * len(piece))
        return ids, word_index

    def sentence(self, text: str) -> list[int]:
        return self.words(text.split())[0]

    def info(self) -> dict:
        return {"tokenizer": self.name, "vocab_size": self.vocab_size, "n_embeddings": self.n_embeddings,
                **{k: getattr(self.specials, k) for k in ("pad", "cls", "sep", "mask", "unk")}}  # fmt: skip
