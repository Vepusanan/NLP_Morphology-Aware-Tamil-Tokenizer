"""The fine-tuning tasks, loaded from the Hugging Face Hub at pinned revisions.

    news       IndicGLUE iNLTK headlines, Tamil (inltkh.ta): 3 classes, 5,346 / 669 / 669
    ner        WikiANN Tamil: PER, ORG, LOC in IOB2 tags, 15,000 / 1,000 / 1,000
    sentiment  IndicSentiment, Tamil: positive / negative. It has no training
               split (156 validation + 1,000 test rows), so the 1,154 labelled
               rows are pooled and split 70/15/15, stratified, with seed 42. The
               scores are fair across tokenizers but not comparable to papers
               that use the official split.

None of the three dataset cards states a licence clearly (see data/SOURCES.md).
Text is passed through normalize() like the corpus; NER words one by one.
"""

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field

from tamiltok.normalize import normalize


@dataclass
class Example:
    text: str = ""  # classification
    words: list[str] = field(default_factory=list)  # NER
    label: int = 0  # classification
    tags: list[int] = field(default_factory=list)  # NER, one per word


@dataclass
class Task:
    name: str
    kind: str  # "classification" or "ner"
    labels: list[str]
    splits: dict[str, list[Example]]
    source: str


SOURCES = {
    "news": ("ai4bharat/indic_glue", "6dcbebd49d6b12965d433bffcd07e9a786211703"),
    "ner": ("unimelb-nlp/wikiann", "f0a3be6dc5564c0cc4150bb660144800a1f539d4"),
    "sentiment": ("ai4bharat/IndicSentiment", "dc8f3f66886531c6897fedffca1e938a68fc5013"),
}
TASKS = tuple(SOURCES)


def _download(repo: str, revision: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def _parquet(repo: str, revision: str, filename: str):
    import pyarrow.parquet as pq

    return pq.read_table(_download(repo, revision, filename))


def _class_names(table, column: str) -> list[str] | None:
    """ClassLabel names stored by `datasets` in the parquet metadata, if any."""
    meta = (table.schema.metadata or {}).get(b"huggingface")
    if not meta:
        return None
    feature = json.loads(meta)["info"]["features"].get(column, {})
    feature = feature.get("feature", feature)  # a list of labels (NER) wraps the ClassLabel
    return feature.get("names")


def _news() -> Task:
    repo, rev = SOURCES["news"]
    tables = {s: _parquet(repo, rev, f"inltkh.ta/{s}-00000-of-00001.parquet") for s in ("train", "validation", "test")}
    raw = sorted({int(x) for t in tables.values() for x in t.column("label").to_pylist()})
    names = _class_names(tables["train"], "label")
    index = {v: i for i, v in enumerate(raw)}  # only 3 of the label values occur for Tamil: renumber 0..2
    labels = [names[v] if names and v < len(names) else f"class_{v}" for v in raw]
    splits = {s: [Example(text=normalize(t), label=index[int(y)])
                  for t, y in zip(tb.column("text").to_pylist(), tb.column("label").to_pylist())]
              for s, tb in tables.items()}  # fmt: skip
    return Task("news", "classification", labels, splits, f"{repo}@{rev[:7]} inltkh.ta")


def _ner() -> Task:
    repo, rev = SOURCES["ner"]
    tables = {s: _parquet(repo, rev, f"ta/{s}-00000-of-00001.parquet") for s in ("train", "validation", "test")}
    names = _class_names(tables["train"], "ner_tags") or ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
    splits = {}
    for s, tb in tables.items():
        rows = []
        for words, tags in zip(tb.column("tokens").to_pylist(), tb.column("ner_tags").to_pylist()):
            words = [normalize(w) or w for w in words]  # keep a word that normalizes to nothing
            rows.append(Example(words=words, tags=list(tags)))
        splits[s] = rows
    return Task("ner", "ner", list(names), splits, f"{repo}@{rev[:7]} ta")


def _sentiment(seed: int = 42) -> Task:
    repo, rev = SOURCES["sentiment"]
    rows = []
    for s in ("validation", "test"):
        text = open(_download(repo, rev, f"data/{s}/ta.json"), encoding="utf-8").read()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        rows += [r for r in data if r.get("LABEL") in ("Positive", "Negative") and r.get("INDIC REVIEW")]
    labels = ["Negative", "Positive"]
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["LABEL"]].append(Example(text=normalize(r["INDIC REVIEW"]), label=labels.index(r["LABEL"])))
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for label in labels:  # stratified 70/15/15
        group = by_label[label]
        rng.shuffle(group)
        a, b = int(0.7 * len(group)), int(0.85 * len(group))
        splits["train"] += group[:a]
        splits["validation"] += group[a:b]
        splits["test"] += group[b:]
    for split in splits.values():
        rng.shuffle(split)
    return Task("sentiment", "classification", labels, splits, f"{repo}@{rev[:7]} ta, pooled 70/15/15 seed {seed}")


def load(name: str) -> Task:
    loaders = {"news": _news, "ner": _ner, "sentiment": _sentiment}
    if name not in loaders:
        raise KeyError(f"unknown task {name!r}; known: {', '.join(TASKS)}")
    return loaders[name]()


def subsample(examples: list[Example], fraction: float, seed: int = 42) -> list[Example]:
    """A fixed fraction of the examples (at least 8), for quick end-to-end tests."""
    if fraction >= 1.0:
        return examples
    rng = random.Random(seed)
    k = max(8, int(len(examples) * fraction))
    return rng.sample(examples, min(k, len(examples)))
