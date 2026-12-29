"""Fine-tune a pretrained tiny BERT (or a randomly initialised one) on one task with one seed.

NER label alignment. WikiANN labels words, but the model sees tokens, and one
word can be several tokens (மாவட்டத்தில் -> ▁மாவட்ட த்தில்). So:
- the first token of each word gets the word's label (B-LOC, I-PER, O, ...);
- every other token of the word, and [CLS], [SEP], [PAD], gets -100, which
  the loss ignores. The model is trained and judged once per word, not once
  per token, so a tokenizer that cuts words into more pieces is neither
  rewarded nor punished by having more labelled positions.
- At prediction time the word's label is read from its first token, and the
  word-level tags are scored with seqeval (entity-level F1: an entity counts
  only if its type and its exact span are right).
Words that don't fit in max_length are predicted "O" and so count against
the model; the share of such words is recorded per run.

Model selection: train for a fixed number of epochs, keep the epoch with the
best validation score (macro F1, or entity F1 for NER) and report test at
that epoch. Same settings for every tokenizer.
"""

import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from tamiltok.downstream.encoding import WordEncoder
from tamiltok.downstream.mlm import IGNORE, PretrainConfig, _optimizer, _save_atomic, bert_config, pick_device
from tamiltok.downstream.tasks import Example, Task


@dataclass
class FinetuneConfig:
    learning_rate: float = 1e-4
    batch_size: int = 32
    epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_length: int = 256
    fp16: bool = True


@dataclass
class Encoded:
    ids: list[int]
    labels: list[int] | int  # per token (NER) or one label (classification)
    first: list[int | None] | None = None  # NER: position of each word's first token, None if cut


def encode_classification(encoder: WordEncoder, ex: Example, max_length: int) -> tuple[Encoded, bool]:
    ids = encoder.sentence(ex.text)
    cut = len(ids) > max_length - 2
    return Encoded([encoder.specials.cls, *ids[: max_length - 2], encoder.specials.sep], ex.label), cut


def encode_ner(encoder: WordEncoder, ex: Example, max_length: int) -> tuple[Encoded, int]:
    """[CLS] word tokens [SEP], with the word's tag on its first token and -100 elsewhere."""
    ids, labels, first = [encoder.specials.cls], [IGNORE], []
    full = False
    for word, tag in zip(ex.words, ex.tags):
        piece = encoder.word(word)
        if full or len(ids) + len(piece) > max_length - 1:
            full = True
            first.append(None)  # doesn't fit: predicted "O"
            continue
        first.append(len(ids))
        ids.extend(piece)
        labels.extend([tag] + [IGNORE] * (len(piece) - 1))
    ids.append(encoder.specials.sep)
    labels.append(IGNORE)
    return Encoded(ids, labels, first), sum(f is None for f in first)


def _batch(items: list[Encoded], pad: int, ner: bool, device) -> dict[str, torch.Tensor]:
    width = max(len(e.ids) for e in items)
    ids = torch.full((len(items), width), pad, dtype=torch.long)
    att = torch.zeros((len(items), width), dtype=torch.long)
    labels = torch.full((len(items), width), IGNORE, dtype=torch.long) if ner else torch.zeros(len(items), dtype=torch.long)
    for i, e in enumerate(items):
        ids[i, : len(e.ids)] = torch.tensor(e.ids)
        att[i, : len(e.ids)] = 1
        if ner:
            labels[i, : len(e.labels)] = torch.tensor(e.labels)
        else:
            labels[i] = e.labels
    return {"input_ids": ids.to(device), "attention_mask": att.to(device), "labels": labels.to(device)}


@torch.no_grad()
def predict(model, items: list[Encoded], pad: int, ner: bool, device, batch_size: int = 64):
    """Class ids (classification) or, per example, a tag id per word (NER; cut words get 0 = "O")."""
    model.eval()
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        logits = model(**{k: v for k, v in _batch(chunk, pad, ner, device).items() if k != "labels"}).logits
        best = logits.argmax(-1).cpu()
        for i, e in enumerate(chunk):
            out.append([int(best[i, p]) if p is not None else 0 for p in e.first] if ner else int(best[i]))
    model.train()
    return out


def score(task: Task, predictions, examples: list[Example]) -> dict[str, float]:
    if task.kind == "ner":
        from seqeval.metrics import f1_score, precision_score, recall_score

        gold = [[task.labels[t] for t in ex.tags] for ex in examples]
        pred = [[task.labels[t] for t in p] for p in predictions]
        return {"entity_precision": precision_score(gold, pred), "entity_recall": recall_score(gold, pred),
                "entity_f1": f1_score(gold, pred)}  # fmt: skip
    from sklearn.metrics import accuracy_score, f1_score

    gold = [ex.label for ex in examples]
    return {"accuracy": accuracy_score(gold, predictions),
            "macro_f1": f1_score(gold, predictions, average="macro", labels=list(range(len(task.labels))))}  # fmt: skip


def main_metric(task: Task) -> str:
    return "entity_f1" if task.kind == "ner" else "macro_f1"


def build_model(task: Task, encoder: WordEncoder, pretrained: Path | None, scratch_config: PretrainConfig | None):
    from transformers import BertForSequenceClassification, BertForTokenClassification

    cls = BertForTokenClassification if task.kind == "ner" else BertForSequenceClassification
    names = {"id2label": dict(enumerate(task.labels)), "label2id": {n: i for i, n in enumerate(task.labels)}}
    if pretrained is not None:
        return cls.from_pretrained(pretrained, num_labels=len(task.labels), **names)
    return cls(bert_config(encoder, scratch_config, num_labels=len(task.labels), **names))


def finetune(task: Task, encoder: WordEncoder, seed: int, cfg: FinetuneConfig, work_dir: Path,
             pretrained: Path | None = None, scratch_config: PretrainConfig | None = None,
             device: str = "auto", log=print) -> dict:  # fmt: skip
    """Train on task train, pick the best epoch on validation, score test. Resumes from work_dir."""
    from transformers import get_linear_schedule_with_warmup

    dev_ = pick_device(device)
    random.seed(seed)
    torch.manual_seed(seed)
    ner = task.kind == "ner"
    enc = {}
    cut = {}
    for split, examples in task.splits.items():
        pairs = [(encode_ner if ner else encode_classification)(encoder, ex, cfg.max_length) for ex in examples]
        enc[split] = [p[0] for p in pairs]
        units = sum(len(ex.words) for ex in examples) if ner else len(examples)
        cut[split] = sum(int(p[1]) for p in pairs) / max(1, units)
    model = build_model(task, encoder, pretrained, scratch_config).to(dev_)
    optimizer = _optimizer(model, cfg.learning_rate, cfg.weight_decay)
    steps_per_epoch = math.ceil(len(enc["train"]) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)
    use_fp16 = cfg.fp16 and dev_.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    metric = main_metric(task)

    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt = work_dir / "checkpoint.pt"
    epoch, best, best_state, history, seconds = 0, -1.0, None, [], 0.0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev_, weights_only=False)
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"])
        scaler.load_state_dict(s["scaler"])
        torch.set_rng_state(s["rng"])
        epoch, best, best_state, history, seconds = s["epoch"], s["best"], s["best_state"], s["history"], s["seconds"]
        log(f"  resumed after epoch {epoch}")

    model.train()
    while epoch < cfg.epochs:
        started = time.time()
        order = list(range(len(enc["train"])))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for start in range(0, len(order), cfg.batch_size):
            batch = _batch([enc["train"][i] for i in order[start : start + cfg.batch_size]],
                           encoder.specials.pad, ner, dev_)  # fmt: skip
            with torch.autocast(device_type=dev_.type, dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        epoch += 1
        val = score(task, predict(model, enc["validation"], encoder.specials.pad, ner, dev_), task.splits["validation"])
        history.append(val[metric])
        if val[metric] > best:
            best = val[metric]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        seconds += time.time() - started
        log(f"  epoch {epoch}/{cfg.epochs}: validation {metric} {val[metric]:.4f}")
        _save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                      "epoch": epoch, "best": best, "best_state": best_state, "history": history,
                      "seconds": seconds}, ckpt)  # fmt: skip

    model.load_state_dict(best_state)
    test = score(task, predict(model, enc["test"], encoder.specials.pad, ner, dev_), task.splits["test"])
    return {
        "best_epoch": history.index(best) + 1,
        "validation": best,
        "test": test,
        "train_examples": len(enc["train"]),
        "truncated_share": cut["test"],
        "seconds": seconds,
        "history": history,
        "config": asdict(cfg),
    }
