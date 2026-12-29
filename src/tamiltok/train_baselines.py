"""Training for the baseline tokenizers: BPE, Unigram and WordPiece.

All three train on the same text file with the same vocabulary sizes, and
are wrapped in one class, BaselineTokenizer, with tokenize(word), so
evaluate.py treats them the same way.

BPE and Unigram use SentencePiece. WordPiece uses Hugging Face tokenizers.
Note that HF's WordPieceTrainer chooses merges by pair frequency, as BPE does,
not by the likelihood score in the original WordPiece paper. What differs from
BPE is how a word is tokenized (greedy longest match first) and the ## marker.
"""

import os
import random
from pathlib import Path

ALGORITHMS = ("bpe", "unigram", "wordpiece")
VOCAB_SIZES = (8000, 16000, 32000)
WORDPIECE_SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]


def model_name(algorithm: str, vocab_size: int) -> str:
    """bpe, 8000 -> "bpe-8k"."""
    return f"{algorithm}-{vocab_size // 1000}k"


def model_path(models_dir: Path, algorithm: str, vocab_size: int) -> Path:
    """Where a trained baseline lives: a .model file for SentencePiece, a .json for HF."""
    name = model_name(algorithm, vocab_size)
    return models_dir / "baselines" / (f"{name}.json" if algorithm == "wordpiece" else f"{name}.model")


def make_training_sample(source: Path, out: Path, n_sentences: int, seed: int = 42) -> Path:
    """Write a fixed random sample of lines from `source` to `out` (one pass to count, one to write).

    All baselines train on this same file. The same source, size and seed always
    give the same sample, so it can be rebuilt instead of shared.
    """
    with source.open(encoding="utf-8") as f:
        total = sum(1 for _ in f)
    if n_sentences <= 0 or n_sentences >= total:
        raise ValueError(f"sample size must be between 1 and {total - 1}; use the source file directly instead")
    keep = set(random.Random(seed).sample(range(total), n_sentences))
    out.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as f, out.open("w", encoding="utf-8", newline="\n") as w:
        for i, line in enumerate(f):
            if i in keep:
                w.write(line)
    return out


def train_sentencepiece(algorithm: str, vocab_size: int, train_file: Path, out: Path) -> Path:
    """Train a SentencePiece BPE or Unigram model. Writes `out` (.model) and a .vocab next to it."""
    import sentencepiece as spm

    if algorithm not in ("bpe", "unigram"):
        raise ValueError(f"SentencePiece trains bpe or unigram, not {algorithm!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(train_file),
        model_prefix=str(out.with_suffix("")),  # writes <prefix>.model and <prefix>.vocab
        model_type=algorithm,
        vocab_size=vocab_size,  # includes the 4 special pieces and the 256 byte pieces
        # Every character in the training text gets a piece, so no Tamil letter
        # becomes unknown. The default 0.9995 drops the rarest characters.
        character_coverage=1.0,
        # No normalization: the text was already normalized in Step 2, and
        # SentencePiece's default (NFKC) would be a second, different rule.
        normalization_rule_name="identity",
        # A character not in the vocabulary is encoded as its UTF-8 bytes
        # (<0xE0> ...) instead of <unk>, so nothing is lost.
        byte_fallback=True,
        # Use every line of the file. We pick the training sample ourselves,
        # so all three algorithms see exactly the same sentences.
        input_sentence_size=0,
        # Longest sentence to use, in bytes. The default 4192 silently skips
        # long sentences, and a Tamil character is 3 bytes.
        max_sentence_length=32768,
        # Longest piece, in code points. This is the default, made explicit:
        # about 7 Tamil letters, longer than most words.
        max_sentencepiece_length=16,
        num_threads=os.cpu_count() or 1,
        # Fixed ids for the special pieces; pad is added for Step 9's model.
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        minloglevel=2,  # print warnings and errors only
    )
    return out


def train_wordpiece(vocab_size: int, train_file: Path, out: Path) -> Path:
    """Train a Hugging Face WordPiece tokenizer and save it as one JSON file."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    # The longest word WordPiece will try to split; longer words become [UNK].
    # 100 is the BERT default and longer than any real Tamil word.
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", continuing_subword_prefix="##", max_input_chars_per_word=100))
    # No normalizer at all. BERT's defaults (lowercasing, NFD, strip_accents)
    # delete combining marks, and Tamil vowel signs and pulli are combining
    # marks: the text would silently lose its vowels.
    tok.normalizer = None
    # Split words the way SentencePiece does by default: at whitespace, around
    # punctuation, and where the script changes (Tamil, Latin, digits).
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation(), pre_tokenizers.UnicodeScripts()]
    )
    tok.decoder = decoders.WordPiece(prefix="##")
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,  # includes the special tokens and the alphabet
        min_frequency=0,  # no minimum count for a merge; vocab_size alone decides when to stop
        special_tokens=WORDPIECE_SPECIAL_TOKENS,  # BERT's, needed in Step 9
        # limit_alphabet is left unset, so every character is kept (matches character_coverage=1.0).
        continuing_subword_prefix="##",  # marks a piece that continues a word
        show_progress=False,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.train([str(train_file)], trainer)
    tok.save(str(out))
    return out


def train(algorithm: str, vocab_size: int, train_file: Path, models_dir: Path) -> Path:
    out = model_path(models_dir, algorithm, vocab_size)
    if algorithm == "wordpiece":
        return train_wordpiece(vocab_size, train_file, out)
    return train_sentencepiece(algorithm, vocab_size, train_file, out)


class BaselineTokenizer:
    """A trained SentencePiece (.model) or HF tokenizers (.json) file behind one interface.

    tokenize(word) returns the pieces as strings, with SentencePiece's ▁ and
    WordPiece's ## left on (metrics.py strips them). If SentencePiece falls
    back to bytes for an unseen character, all pieces of that word are
    returned as bytes, which metrics.py also understands.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found; train it with scripts/train_baselines.py")
        if self.path.suffix == ".model":
            import sentencepiece as spm

            self._sp = spm.SentencePieceProcessor(model_file=str(self.path))
            self.vocab_size = self._sp.get_piece_size()
        else:
            from tokenizers import Tokenizer

            self._hf = Tokenizer.from_file(str(self.path))
            self.vocab_size = self._hf.get_vocab_size()

    def ids(self, word: str) -> list[int]:
        """Token ids of one word (no special tokens), for training models."""
        if self.path.suffix == ".model":
            return self._sp.encode(word)
        return self._hf.encode(word, add_special_tokens=False).ids

    def token_id(self, token: str) -> int | None:
        """The id of a token such as "<pad>" or "[MASK]", or None if the vocabulary lacks it."""
        if self.path.suffix == ".model":
            i = self._sp.piece_to_id(token)
            return i if self._sp.id_to_piece(i) == token else None
        return self._hf.token_to_id(token)

    def tokenize(self, word: str) -> list[str] | list[bytes]:
        if self.path.suffix != ".model":
            return self._hf.encode(word, add_special_tokens=False).tokens
        ids = self._sp.encode(word)
        if not any(self._sp.is_byte(i) for i in ids):
            return [self._sp.id_to_piece(i) for i in ids]
        pieces = []
        for i in ids:
            piece = self._sp.id_to_piece(i)
            if self._sp.is_byte(i):
                pieces.append(bytes([int(piece[3:-1], 16)]))  # "<0xE0>" -> b"\xe0"
            else:
                pieces.append(piece.lstrip("▁").encode("utf-8"))
        return pieces
