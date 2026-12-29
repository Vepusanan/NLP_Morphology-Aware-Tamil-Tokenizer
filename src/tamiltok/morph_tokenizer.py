"""The morphology-aware tokenizer: segment every word first, then BPE or Unigram inside each morph.

A Hugging Face tokenizer first splits text into pre-tokens and only ever
merges (BPE) or picks pieces (Unigram) inside one pre-token. Here every morph
is its own pre-token, so no token can cross a morph boundary. ▁ marks the
first morph of each word, so the text can be rebuilt:

    text:        வீடுகளில் குழந்தைகள்
    segmented:   வீடு | கள | ில்   குழந்தை | கள்
    pre-tokens:  ▁வீடு  கள  ில்  ▁குழந்தை  கள்

How text becomes pre-tokens (pretokens() below; the HF pre-tokenizer does
exactly the same and keeps character offsets):

1. Split on spaces. Each space becomes the ▁ of the pre-token after it; the
   first word gets a ▁ too, as SentencePiece adds one. Two spaces in a row
   give a pre-token that is just ▁, so every space survives.
2. Split each word into runs: Tamil-block text, other letters (Latin...),
   digits, and single other characters (punctuation, symbols, newlines).
3. Segment each Tamil run with the segmenter (cached, as Tamil repeats word
   forms a lot). Other runs stay whole.

The vocabulary has the 256 byte tokens <0x00>..<0xFF>, as the SentencePiece
baselines do, so a character never seen in training is spelled in bytes and
decode(encode(text)) == text for any text. The one exception is text that
already contains ▁ (U+2581), which would come back as a space.

Text should already be normalized (normalize.py). No normalizer is added
here, by design.
"""

import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

from tokenizers import NormalizedString, PreTokenizedString, Tokenizer, decoders, pre_tokenizers

from tamiltok.segmenter.base import Segmenter

MARKER = "▁"
SPECIAL_TOKENS = ["<unk>", "<s>", "</s>", "<pad>"]  # the same four as the SentencePiece baselines
BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]
_BYTE = re.compile(r"<0x([0-9A-F]{2})>")
# Runs inside one space-free word: Tamil block, other letters, digits, or any single other character.
_RUNS = re.compile(r"[\u0b80-\u0bff]+|[^\W\d_]+|\d+|.", re.S)
_TAMIL_RUN = re.compile(r"[\u0b80-\u0bff]")

Span = tuple[int, int, bool]  # start, end, whether a ▁ must be prepended


class NoSegmenter(Segmenter):
    """Every word is one morph: the same pipeline with no segmentation, as a control."""

    name = "none"

    def _segment(self, word: str) -> list[str]:
        return [word]


class OracleSegmenter(Segmenter):
    """Gold segmentation for gold words, another segmenter for the rest. For evaluation only."""

    def __init__(self, gold: dict[str, list[str]], fallback: Segmenter):
        self.gold = gold
        self.fallback = fallback
        self.name = f"oracle+{fallback.name}"

    def _segment(self, word: str) -> list[str]:
        return self.gold.get(word) or self.fallback.segment(word)


def decoder() -> decoders.Decoder:
    # Bytes back to characters, everything into one string, ▁ back to spaces,
    # then drop the one ▁ added before the first word. (decoders.Metaspace is
    # not used: it drops spaces from a lone ▁ token, so double spaces would be lost.)
    return decoders.Sequence(
        [decoders.ByteFallback(), decoders.Fuse(), decoders.Replace(MARKER, " "), decoders.Strip(" ", 1, 0)]
    )


class MorphTokenizer:
    """A segmenter plus a trained HF BPE or Unigram model, behind the same interface as the baselines."""

    def __init__(self, tokenizer: Tokenizer, segmenter: Segmenter, name: str = "morph"):
        self.segmenter = segmenter
        self.name = name
        self._cache: dict[str, list[str]] = {}
        self.hf = tokenizer
        self.hf.normalizer = None
        self.hf.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(_MorphPreTokenizer(self))
        self.hf.decoder = decoder()
        self.vocab_size = tokenizer.get_vocab_size()

    # --- segmentation into pre-tokens -----------------------------------------

    def segment(self, run: str) -> list[str]:
        """Morphs of one Tamil run, cached."""
        pieces = self._cache.get(run)
        if pieces is None:
            pieces = self._cache[run] = self.segmenter.segment(run)
        return pieces

    def prime(self, runs: Iterable[str]) -> None:
        """Segment many runs at once (much faster for the neural segmenter) and cache them."""
        todo = sorted({r for r in runs if r not in self._cache})
        for run, pieces in zip(todo, self.segmenter.segment_many(todo)):
            self._cache[run] = pieces

    def spans(self, text: str) -> list[Span]:
        out: list[Span] = []
        pos = 0
        # The ▁ added before the text goes on the first pre-token there is. (A
        # zero-length pre-token would be dropped by HF, losing a leading space.)
        prefix = True
        for k, chunk in enumerate(text.split(" ")):
            # The space before this word (none for the first word) becomes its ▁.
            start = pos - 1 if k else pos
            if not chunk and k:
                out.append((start, pos, prefix))  # a lone ▁ for a doubled, leading or trailing space
                prefix = False
            first = True
            for m in _RUNS.finditer(chunk):
                run = m.group()
                morphs = self.segment(run) if _TAMIL_RUN.match(run) else [run]
                at = pos + m.start()
                for morph in morphs:
                    end = at + len(morph)
                    out.append((start if first else at, end, prefix))
                    first, at, prefix = False, end, False
            pos += len(chunk) + 1
        return out

    def pretokens(self, text: str) -> list[str]:
        """The pre-tokens of text as strings: ▁ on the first morph of every word."""
        return [(MARKER if pre else "") + text[a:b].replace(" ", MARKER) for a, b, pre in self.spans(text)]

    # --- the tokenizer interface ----------------------------------------------

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False).ids

    def encode_tokens(self, text: str) -> list[str]:
        return self.hf.encode(text, add_special_tokens=False).tokens

    def ids(self, word: str) -> list[int]:
        """Token ids of one word (no special tokens), for training models."""
        return self.encode(word)

    def token_id(self, token: str) -> int | None:
        return self.hf.token_to_id(token)

    def decode(self, ids: Sequence[int]) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=False)

    def tokenize(self, word: str) -> list[str] | list[bytes]:
        """Pieces of one word, as evaluate.py expects. All bytes if any piece fell back to bytes."""
        tokens = self.encode_tokens(word)
        if not any(_BYTE.fullmatch(t) for t in tokens):
            return tokens
        return [bytes([int(m.group(1), 16)]) if (m := _BYTE.fullmatch(t)) else t.lstrip(MARKER).encode("utf-8")
                for t in tokens]  # fmt: skip

    # --- files ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write tokenizer.json. Its pre-tokenizer is a placeholder: load with MorphTokenizer.load."""
        save_model(self.hf, path)
        self.hf.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(_MorphPreTokenizer(self))

    @classmethod
    def load(cls, path: str | Path, segmenter: Segmenter, name: str = "morph") -> "MorphTokenizer":
        return cls(Tokenizer.from_file(str(path)), segmenter, name)


class _MorphPreTokenizer:
    """The custom HF pre-tokenizer: cuts each piece of text into the spans of MorphTokenizer.spans."""

    def __init__(self, owner: MorphTokenizer):
        self.owner = owner

    def _split(self, _index: int, normalized: NormalizedString) -> list[NormalizedString]:
        pieces = []
        for start, end, prepend in self.owner.spans(str(normalized)):
            piece = normalized[start:end]
            piece.replace(" ", MARKER)
            if prepend:
                piece.prepend(MARKER)
            pieces.append(piece)
        return pieces

    def pre_tokenize(self, pretok: PreTokenizedString) -> None:
        pretok.split(self._split)


def save_model(tokenizer: Tokenizer, path: str | Path) -> None:
    """Save with a placeholder pre-tokenizer, since a Python one can't be written to JSON.

    WhitespaceSplit is what the model was trained with, on the pre-tokenized
    corpus, so the file alone is right for text already split into pre-tokens.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path))


def add_byte_tokens(tokenizer: Tokenizer) -> Tokenizer:
    """Append <0x00>..<0xFF> to a trained BPE or Unigram vocabulary and turn byte fallback on."""
    data = json.loads(tokenizer.to_str())
    model = data["model"]
    if model["type"] == "BPE":
        vocab = model["vocab"]
        for token in BYTE_TOKENS:
            if token not in vocab:
                vocab[token] = len(vocab)
    elif model["type"] == "Unigram":
        have = {piece for piece, _ in model["vocab"]}
        lowest = min(score for _, score in model["vocab"]) if model["vocab"] else 0.0
        # A score below every real piece: bytes are used only for characters nothing else covers.
        model["vocab"] += [[t, lowest - 10.0] for t in BYTE_TOKENS if t not in have]
    else:
        raise ValueError(f"byte tokens for a {model['type']} model are not supported")
    model["byte_fallback"] = True
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def pretokenized_lines(lines: Iterable[str], morph: Callable[[str], list[str]]) -> Iterator[str]:
    """One output line per input line: its pre-tokens joined by spaces (pre-tokens never contain one)."""
    for line in lines:
        yield " ".join(morph(line.rstrip("\n")))
