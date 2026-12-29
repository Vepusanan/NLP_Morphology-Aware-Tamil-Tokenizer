"""Masked-language-model pretraining of a tiny BERT, resumable after a disconnect.

The data collator (MLMCollator) turns a list of sentences into one batch:
1. Each sentence becomes [CLS] tokens [SEP], cut to max_length, and the
   batch is padded to its longest sentence (dynamic padding: no compute is
   spent on padding beyond that).
2. 15% of the real token positions are picked; [CLS], [SEP], [PAD] are never
   picked. Every sentence gets at least one.
3. Of the picked positions, 80% are replaced by [MASK], 10% by a random
   token, and 10% are left as they are. The model must predict the original
   token at all picked positions, so it can't learn "only [MASK] needs
   predicting", and it keeps a useful representation of unmasked tokens.
4. labels holds the original id at picked positions and -100 everywhere
   else; the loss ignores -100.
The random choices come from a generator seeded with the step number, so a
resumed run masks exactly as an uninterrupted one would.
"""

import csv
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from tamiltok.downstream.corpus import Encoded
from tamiltok.downstream.encoding import WordEncoder

IGNORE = -100


@dataclass
class PretrainConfig:
    hidden_size: int = 256
    num_layers: int = 4
    num_heads: int = 4
    intermediate_size: int = 1024
    dropout: float = 0.1
    max_length: int = 256  # tokens incl. [CLS] and [SEP]; same for every tokenizer
    batch_size: int = 128
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    epochs: int = 3
    max_steps: int = 0  # if > 0, stop here instead (for quick tests)
    mask_prob: float = 0.15
    seed: int = 42
    grad_clip: float = 1.0
    fp16: bool = True  # used only on a CUDA GPU
    save_every: int = 1000  # steps between checkpoints
    log_every: int = 100
    eval_sentences: int = 2000  # from dev.txt, for the held-out MLM loss

    @classmethod
    def from_json(cls, path: str | Path, **overrides) -> "PretrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
        data |= {k: v for k, v in overrides.items() if v is not None}
        return cls(**data)


class MLMCollator:
    def __init__(self, encoder: WordEncoder, max_length: int, mask_prob: float = 0.15):
        self.sp = encoder.specials
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.special = torch.tensor(sorted(encoder.special_ids))
        allowed = torch.ones(encoder.n_embeddings, dtype=torch.bool)
        allowed[self.special] = False
        self.random_pool = allowed.nonzero().squeeze(1)  # ids a "random token" may be

    def pad(self, sentences: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """[CLS] ids [SEP], cut to max_length, padded to the longest in the batch."""
        rows = [[self.sp.cls, *s[: self.max_length - 2].tolist(), self.sp.sep] for s in sentences]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.sp.pad, dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            attention[i, : len(r)] = 1
        return ids, attention

    def __call__(self, sentences: Sequence[np.ndarray], generator: torch.Generator) -> dict[str, torch.Tensor]:
        ids, attention = self.pad(sentences)
        eligible = (attention == 1) & ~torch.isin(ids, self.special)
        picked = (torch.rand(ids.shape, generator=generator) < self.mask_prob) & eligible
        for row in (~picked.any(1)).nonzero().squeeze(1).tolist():  # at least one per sentence
            options = eligible[row].nonzero().squeeze(1)
            if len(options):
                picked[row, options[torch.randint(len(options), (1,), generator=generator)]] = True
        labels = torch.where(picked, ids, torch.full_like(ids, IGNORE))
        roll = torch.rand(ids.shape, generator=generator)
        to_mask = picked & (roll < 0.8)
        to_random = picked & (roll >= 0.8) & (roll < 0.9)
        random_ids = self.random_pool[torch.randint(len(self.random_pool), ids.shape, generator=generator)]
        ids = torch.where(to_mask, torch.full_like(ids, self.sp.mask), ids)
        ids = torch.where(to_random, random_ids, ids)
        return {"input_ids": ids, "attention_mask": attention, "labels": labels}


def bert_config(encoder: WordEncoder, cfg: PretrainConfig, **extra):
    from transformers import BertConfig

    return BertConfig(
        vocab_size=encoder.n_embeddings,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_heads,
        intermediate_size=cfg.intermediate_size,
        hidden_dropout_prob=cfg.dropout,
        attention_probs_dropout_prob=cfg.dropout,
        max_position_embeddings=cfg.max_length,
        type_vocab_size=1,
        pad_token_id=encoder.specials.pad,
        **extra,
    )


def masked_loss(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
    """The MLM loss, with the output layer applied only at the picked positions.

    BertForMaskedLM(**batch) would compute vocabulary-sized logits at every
    position and then ignore the 85% labelled -100. Same loss, a fraction of the work.
    """
    hidden = model.bert(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    picked = batch["labels"] != IGNORE
    logits = model.cls(hidden[picked])
    return torch.nn.functional.cross_entropy(logits.float(), batch["labels"][picked]), int(picked.sum())


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _optimizer(model, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "LayerNorm" in n else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # a disconnect mid-save leaves the old checkpoint intact


@torch.no_grad()
def mlm_loss(model, data: Encoded, collator: MLMCollator, batch_size: int, device, seed: int = 0) -> float:
    """Mean masked-token loss on data with fixed masks. Not comparable across tokenizers (different vocabularies)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for start in range(0, len(data), batch_size):
        batch = collator([data.sentence(i) for i in range(start, min(start + batch_size, len(data)))], gen)
        loss, k = masked_loss(model, {k: v.to(device) for k, v in batch.items()})
        total += loss.item() * k
        n += k
    model.train()
    return total / max(1, n)


def pretrain(encoder: WordEncoder, data: Encoded, dev: Encoded, cfg: PretrainConfig, run_dir: Path,
             device: str = "auto", max_minutes: float = 0, stop_after_steps: int = 0, log=print) -> bool:  # fmt: skip
    """Train, or resume, the run in run_dir. Returns True when finished, False if stopped early.

    max_minutes / stop_after_steps: save a checkpoint and stop after that long / at that step
    (running again resumes). Neither changes the training itself.
    """
    from transformers import BertForMaskedLM, get_linear_schedule_with_warmup

    run_dir.mkdir(parents=True, exist_ok=True)
    dev_ = pick_device(device)
    config_path = run_dir / "pretrain_config.json"
    settings = {"config": asdict(cfg), "encoder": encoder.info(), "data": data.meta.get("source", {})}
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved != settings:
            raise SystemExit(f"{run_dir} was started with different settings; use a new run name or delete it.")
    else:
        config_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")

    torch.manual_seed(cfg.seed)
    model = BertForMaskedLM(bert_config(encoder, cfg)).to(dev_)
    collator = MLMCollator(encoder, cfg.max_length, cfg.mask_prob)
    steps_per_epoch = math.ceil(len(data) / cfg.batch_size)
    total = cfg.max_steps or cfg.epochs * steps_per_epoch
    optimizer = _optimizer(model, cfg.learning_rate, cfg.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)
    use_fp16 = cfg.fp16 and dev_.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    step = 0
    ckpt = run_dir / "checkpoint.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=dev_, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if dev_.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step = state["step"]
        log(f"  resumed at step {step:,} of {total:,}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  {n_params / 1e6:.1f}M parameters, {len(data):,} sentences, {steps_per_epoch:,} steps per epoch, "
        f"{total:,} steps, device {dev_}{' fp16' if use_fp16 else ''}")  # fmt: skip

    def save() -> None:
        _save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "step": step,
                      "rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if dev_.type == "cuda" else None}, ckpt)  # fmt: skip

    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    started = time.time()
    model.train()
    order, order_epoch = None, -1
    with log_path.open("a", encoding="utf-8", newline="") as lf:
        writer = csv.writer(lf)
        if new_log:
            writer.writerow(["step", "epoch", "loss", "lr", "dev_loss", "seconds"])
        running, count = 0.0, 0
        while step < total:
            epoch = step // steps_per_epoch
            if epoch != order_epoch:
                order = np.random.default_rng(cfg.seed + epoch).permutation(len(data))
                order_epoch = epoch
            i = step % steps_per_epoch
            idx = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + step)
            batch = {k: v.to(dev_) for k, v in collator([data.sentence(j) for j in idx], gen).items()}
            with torch.autocast(device_type=dev_.type, dtype=torch.float16, enabled=use_fp16):
                loss, _ = masked_loss(model, batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            count += 1
            end_of_epoch = step % steps_per_epoch == 0 or step == total
            if step % cfg.log_every == 0 or end_of_epoch:
                dev_loss = mlm_loss(model, dev, collator, cfg.batch_size, dev_) if end_of_epoch else ""
                writer.writerow([step, epoch, f"{running / count:.4f}", f"{scheduler.get_last_lr()[0]:.2e}",
                                 f"{dev_loss:.4f}" if dev_loss != "" else "", f"{time.time() - started:.0f}"])  # fmt: skip
                lf.flush()
                log(f"  step {step:,}/{total:,} loss {running / count:.4f}"
                    + (f" dev loss {dev_loss:.4f}" if dev_loss != "" else ""))  # fmt: skip
                running, count = 0.0, 0
            if step % cfg.save_every == 0 or end_of_epoch:
                save()
            out_of_time = max_minutes and (time.time() - started) / 60 > max_minutes
            if (out_of_time or (stop_after_steps and step >= stop_after_steps)) and step < total:
                save()
                log(f"  stopped at step {step:,}; run the same command to resume")
                return False
    save()
    final = run_dir / "final"
    model.save_pretrained(final)
    summary = {"steps": step, "parameters": n_params, "dev_mlm_loss": mlm_loss(model, dev, collator, cfg.batch_size, dev_),
               "lengths": data.meta.get("lengths", {}), "encoder": encoder.info(), "config": asdict(cfg)}  # fmt: skip
    (final / "pretrain_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  done: model saved to {final}")
    return True
