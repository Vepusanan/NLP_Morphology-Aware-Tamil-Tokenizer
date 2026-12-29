"""BiLSTM-CRF segmenter in PyTorch: the network learns its own features.

Each code point becomes a learned vector (an embedding). A bidirectional
LSTM reads the word left to right and right to left, so the state at every
position sees the whole word. A linear layer turns each state into a score
for B and for M, and a CRF layer on top picks the best label sequence,
learning label-to-label transition scores as the character CRF does.

Two rules are built in rather than learned: the first code point is always B,
and ் is always M (a morph can't start with pulli). Disallowed labels get a
large negative score, in training and in prediction.

Small-data fixes:
- Early stopping on a held-out slice of the training words (never gold dev,
  which picks the winner, and never test).
- Optional "silver" pretraining: first train on another segmenter's output
  (Morfessor's) for many corpus words, then fine-tune on gold.

Runs on CPU; uses a GPU if one is there.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from tamiltok.metrics import boundary_prf, cut_positions
from tamiltok.segmenter.base import B, PULLI, Segmenter, is_tamil, labels_from_pieces, pieces_from_labels, repair

TAGS = (B, "M")
PAD, UNK = 0, 1
NEG = -1e4  # score for a label that is not allowed


@dataclass
class Config:
    embedding_dim: int = 64
    hidden_dim: int = 128  # per direction
    layers: int = 1
    dropout: float = 0.3
    lr: float = 2e-3
    batch_size: int = 32
    max_epochs: int = 60
    patience: int = 8  # epochs without improvement on the held-out slice before stopping
    held_out: float = 0.1  # share of the training words kept back for early stopping
    silver_epochs: int = 3
    seed: int = 42


class CRF(nn.Module):
    """Linear-chain CRF over emission scores [batch, length, tags], with a mask for padding."""

    def __init__(self, n_tags: int):
        super().__init__()
        self.transitions = nn.Parameter(torch.zeros(n_tags, n_tags))  # [from, to]
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood of the gold tags, averaged over the batch."""
        return (self._log_partition(emissions, mask) - self._score(emissions, tags, mask)).mean()

    def _score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, _ = emissions.shape
        idx = torch.arange(batch, device=emissions.device)
        score = self.start[tags[:, 0]] + emissions[idx, 0, tags[:, 0]]
        for t in range(1, length):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[idx, t, tags[:, t]]
            score = score + step * mask[:, t]
        last = tags[idx, mask.sum(1).long() - 1]
        return score + self.end[last]

    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        alpha = self.start + emissions[:, 0]  # [batch, tags]
        for t in range(1, emissions.shape[1]):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1), dim=1)
            m = mask[:, t].unsqueeze(1)
            alpha = m * nxt + (1 - m) * alpha
        return torch.logsumexp(alpha + self.end, dim=1)

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """Viterbi: the best tag sequence for each word."""
        score = self.start + emissions[:, 0]
        history = []
        for t in range(1, emissions.shape[1]):
            total = score.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1)
            best, arg = total.max(dim=1)
            m = mask[:, t].unsqueeze(1)
            score = m * best + (1 - m) * score
            history.append(arg)
        score = score + self.end
        out = []
        for b in range(emissions.shape[0]):
            n = int(mask[b].sum())
            tag = int(score[b].argmax())
            path = [tag]
            for t in range(n - 1, 0, -1):
                tag = int(history[t - 1][b, tag])
                path.append(tag)
            out.append(path[::-1])
        return out


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, cfg.embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(
            cfg.embedding_dim,
            cfg.hidden_dim,
            num_layers=cfg.layers,
            bidirectional=True,
            batch_first=True,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(2 * cfg.hidden_dim, len(TAGS))
        self.crf = CRF(len(TAGS))

    def emissions(self, ids: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        # Packing makes the backward LSTM start at each word's real end, not at padding.
        lengths = (ids != PAD).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        # torch 2.16's oneDNN LSTM crashes ("could not create a primitive") when
        # predicting one word on a CPU, so the plain kernel is used. It is as fast here.
        onednn = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            states, _ = self.lstm(packed)
        finally:
            torch.backends.mkldnn.enabled = onednn
        states, _ = nn.utils.rnn.pad_packed_sequence(states, batch_first=True, total_length=ids.shape[1])
        scores = self.out(self.dropout(states))
        return scores.masked_fill(~allowed, NEG)


def allowed_tags(word: str) -> list[list[bool]]:
    """Per code point, which of (B, M) is allowed: position 0 must be B, ் must be M."""
    rows = []
    for i, ch in enumerate(word):
        if i == 0:
            rows.append([True, False])
        elif ch == PULLI:
            rows.append([False, True])
        else:
            rows.append([True, True])
    return rows


class NeuralSegmenter(Segmenter):
    def __init__(self, cfg: Config | None = None, name: str = "bilstm-crf"):
        self.cfg = cfg or Config()
        self.name = name
        self.vocab: list[str] = []
        self._index: dict[str, int] = {}
        self.model: BiLSTMCRF | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- data -----------------------------------------------------------------

    def _ids(self, word: str) -> list[int]:
        index = self._index
        return [index.get(ch, UNK) for ch in word]

    def _batch(self, words: Sequence[str], tags: Sequence[Sequence[int]] | None = None):
        length = max(len(w) for w in words)
        ids = torch.full((len(words), length), PAD, dtype=torch.long)
        allowed = torch.ones((len(words), length, len(TAGS)), dtype=torch.bool)
        mask = torch.zeros((len(words), length))
        gold = torch.zeros((len(words), length), dtype=torch.long)
        for b, w in enumerate(words):
            ids[b, : len(w)] = torch.tensor(self._ids(w))
            allowed[b, : len(w)] = torch.tensor(allowed_tags(w))
            mask[b, : len(w)] = 1
            if tags is not None:
                gold[b, : len(w)] = torch.tensor(tags[b])
        d = self.device
        return ids.to(d), allowed.to(d), mask.to(d), gold.to(d)

    # --- training -------------------------------------------------------------

    def fit(
        self,
        words: Sequence[str],
        pieces: Sequence[Sequence[str]],
        silver: Sequence[tuple[str, Sequence[str]]] = (),
        log=print,
    ) -> "NeuralSegmenter":
        cfg = self.cfg
        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        pairs = [(w, list(p)) for w, p in zip(words, pieces) if w]
        silver = [(w, list(p)) for w, p in silver if w]

        chars = Counter(ch for w, _ in pairs + silver for ch in w)
        self.vocab = ["<pad>", "<unk>", *sorted(chars)]
        self._index = {ch: i for i, ch in enumerate(self.vocab)}
        self.model = BiLSTMCRF(len(self.vocab), cfg).to(self.device)

        rng.shuffle(pairs)
        n_held = max(1, int(len(pairs) * cfg.held_out)) if len(pairs) > 1 else 0
        held, train = pairs[:n_held], pairs[n_held:]

        if silver:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
            for epoch in range(cfg.silver_epochs):
                loss = self._epoch(silver, optimizer, rng)
                log(f"  silver epoch {epoch + 1}/{cfg.silver_epochs}: loss {loss:.4f}")

        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        best, best_state, waited = -1.0, None, 0
        for epoch in range(cfg.max_epochs):
            loss = self._epoch(train, optimizer, rng)
            f1 = self._f1(held) if held else 0.0
            if f1 > best:
                best, waited = f1, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                waited += 1
            log(f"  epoch {epoch + 1}: loss {loss:.4f}, held-out F1 {f1:.4f}")
            if held and waited >= cfg.patience:
                break
        if best_state is not None and held:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def _epoch(self, pairs, optimizer, rng) -> float:
        assert self.model is not None
        self.model.train()
        pairs = list(pairs)
        rng.shuffle(pairs)
        total = 0.0
        for start in range(0, len(pairs), self.cfg.batch_size):
            chunk = pairs[start : start + self.cfg.batch_size]
            tags = [[TAGS.index(t) for t in labels_from_pieces(p)] for _, p in chunk]
            ids, allowed, mask, gold = self._batch([w for w, _ in chunk], tags)
            loss = self.model.crf.nll(self.model.emissions(ids, allowed), gold, mask)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(chunk)
        return total / max(1, len(pairs))

    def _f1(self, pairs) -> float:
        predicted = self.segment_many([w for w, _ in pairs])
        scores = boundary_prf([cut_positions(p) for p in predicted], [cut_positions(g) for _, g in pairs])
        return 0.0 if scores.f1 != scores.f1 else scores.f1

    # --- prediction -----------------------------------------------------------

    @torch.no_grad()
    def segment_many(self, words: Sequence[str], batch_size: int = 256) -> list[list[str]]:
        """Segment many words at once (much faster than one at a time)."""
        if self.model is None:
            raise RuntimeError("call fit() or load() first")
        was_training = self.model.training
        self.model.eval()
        out: list[list[str]] = [[] if not w else [w] for w in words]  # empty and non-Tamil words as is
        todo = [(i, w) for i, w in enumerate(words) if is_tamil(w)]
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            ids, allowed, mask, _ = self._batch([w for _, w in chunk])
            paths = self.model.crf.decode(self.model.emissions(ids, allowed), mask)
            for (i, w), path in zip(chunk, paths):
                out[i] = repair(w, pieces_from_labels(w, [TAGS[t] for t in path]))
        self.model.train(was_training)
        return out

    def _segment(self, word: str) -> list[str]:
        return self.segment_many([word])[0]

    # --- saving ---------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise RuntimeError("nothing to save: call fit() first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in self.model.state_dict().items()}
        torch.save({"name": self.name, "config": asdict(self.cfg), "vocab": self.vocab, "state": state}, path)

    @classmethod
    def load(cls, path: str | Path) -> "NeuralSegmenter":
        data = torch.load(path, map_location="cpu", weights_only=True)
        seg = cls(Config(**data["config"]), name=data["name"])
        seg.vocab = data["vocab"]
        seg._index = {ch: i for i, ch in enumerate(seg.vocab)}
        seg.model = BiLSTMCRF(len(seg.vocab), seg.cfg)
        seg.model.load_state_dict(data["state"])
        seg.model.to(seg.device).eval()
        return seg
