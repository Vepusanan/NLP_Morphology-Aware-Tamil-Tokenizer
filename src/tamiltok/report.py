"""Figures and tables for the intrinsic comparison, from results/intrinsic.csv only.

Each figure has one panel per algorithm (BPE, Unigram, WordPiece) and one
line per kind of tokenizer, with vocabulary size on the x-axis:

    SentencePiece baseline   bpe-8k ...
    morph-aware              morph-<segmenter>-bpe-8k ...
    control                  morph-none-bpe-8k ... (same HF pipeline, no segmentation)
    oracle                   morph-<segmenter>-bpe-8k-oracle ... (gold segmentation)

Colours are fixed per kind, so a kind looks the same in every figure. When a
tokenizer was scored more than once on a test set, its latest row is used.
"""

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# Categorical slots 1-4 of the validated default palette, in fixed order.
KIND_COLOURS = {
    "baseline": "#257de0",  # blue
    "morph": "#f47230",  # orange
    "control": "#00b894",  # aqua
    "oracle": "#f2a600",  # yellow
}
TEXT, TEXT_2, GRID = "#1f1f1f", "#666666", "#e7e7e7"
PANELS = {"bpe": "BPE", "unigram": "Unigram", "wordpiece": "WordPiece"}

_BASELINE = re.compile(r"^(bpe|unigram|wordpiece)-(\d+)k$")
_MORPH = re.compile(r"^morph-(.+)-(bpe|unigram)-(\d+)k(-oracle)?$")


@dataclass(frozen=True)
class Parsed:
    kind: str  # baseline, morph, control, oracle
    algorithm: str
    vocab: int
    segmenter: str = ""

    def kind_label(self) -> str:
        """The legend entry: one per kind, the same in every panel."""
        return {
            "baseline": "baseline",
            "morph": f"morph-aware ({self.segmenter})",
            "control": "HF, no segmentation",
            "oracle": "oracle (gold cuts)",
        }[self.kind]

    def label(self) -> str:
        """The direct label at a line's end, naming the baseline's implementation."""
        return {
            "baseline": "SentencePiece" if self.algorithm != "wordpiece" else "HF WordPiece",
            "morph": f"morph-aware ({self.segmenter})",
            "control": "HF, no segmentation",
            "oracle": f"oracle ({self.segmenter} model, gold cuts)",
        }[self.kind]


def parse(name: str) -> Parsed | None:
    """Tokenizer name -> its kind, algorithm and vocabulary size; None for word/char/letter/references."""
    if m := _BASELINE.match(name):
        return Parsed("baseline", m.group(1), int(m.group(2)) * 1000)
    if m := _MORPH.match(name):
        seg, algorithm, k, oracle = m.groups()
        kind = "oracle" if oracle else ("control" if seg == "none" else "morph")
        return Parsed(kind, algorithm, int(k) * 1000, seg)
    return None


def latest_rows(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    """(tokenizer, test_set) -> its most recent row."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["tokenizer"], row["test_set"])
            if key not in out or row["date"] >= out[key]["date"]:
                out[key] = row
    return out


def _value(row: dict[str, str], metric: str) -> float | None:
    v = row.get(metric, "")
    return float(v) if v not in ("", None) else None


def series(rows, test_set: str, metric: str) -> dict[str, dict[Parsed, list[tuple[int, float]]]]:
    """panel -> {first Parsed of a line: [(vocab, value), ...]} for one test set and metric."""
    lines: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
    for (name, ts), row in rows.items():
        p = parse(name)
        if ts != test_set or p is None or (v := _value(row, metric)) is None:
            continue
        lines[(p.algorithm, p.kind, p.segmenter)].append((p.vocab, v))
    out: dict[str, dict[Parsed, list[tuple[int, float]]]] = defaultdict(dict)
    for (algorithm, kind, seg), points in lines.items():
        out[algorithm][Parsed(kind, algorithm, 0, seg)] = sorted(points)
    return out


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so none are closer than gap (keeps their order)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = list(ys)
    for a, b in zip(order, order[1:]):
        if placed[b] - placed[a] < gap:
            placed[b] = placed[a] + gap
    return placed


def line_figure(rows, test_set: str, metric: str, ylabel: str, title: str, out: str | Path) -> Path | None:
    """One panel per algorithm, one line per kind; returns the file written, or None if no data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = series(rows, test_set, metric)
    panels = [a for a in PANELS if a in data]
    if not panels:
        return None
    all_y = [v for a in panels for pts in data[a].values() for _, v in pts]
    lo, hi = min(all_y), max(all_y)
    pad = (hi - lo) * 0.12 or 0.1

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})  # fmt: skip
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 1.2, 3.6), sharey=True, squeeze=False)
    handles = {}
    for ax, algorithm in zip(axes[0], panels):
        ends = []
        for parsed, points in sorted(data[algorithm].items(), key=lambda kv: list(KIND_COLOURS).index(kv[0].kind)):
            xs, ys = zip(*points)
            colour = KIND_COLOURS[parsed.kind]
            (h,) = ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=6,
                           markeredgecolor="white", markeredgewidth=1.5, solid_capstyle="round", zorder=3)  # fmt: skip
            handles.setdefault(parsed.kind_label(), h)
            ends.append((ys[-1], xs[-1], parsed.label()))
        # Direct labels at the right end of each line, nudged apart, in text ink.
        placed = _spread([y for y, _, _ in ends], (hi - lo + 2 * pad) * 0.07)
        for (y, x, label), py in zip(ends, placed):
            ax.annotate(label, (x, y), xytext=(x * 1.12, py), fontsize=8, color=TEXT_2, va="center",
                        annotation_clip=False)  # fmt: skip
        ax.set_xscale("log", base=2)
        sizes = sorted({x for pts in data[algorithm].values() for x, _ in pts})
        ax.set_xticks(sizes, [f"{s // 1000}k" for s in sizes])
        ax.minorticks_off()
        ax.set_xlim(sizes[0] / 1.25, sizes[-1] * 1.25)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(PANELS[algorithm], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("vocabulary size")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=len(handles), frameon=False,
               fontsize=8, bbox_to_anchor=(0.99, 1.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 0.93, 0.95))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def gap_figure(rows, base: str, other: str, metric: str, title: str, out: str | Path) -> Path | None:
    """Horizontal bars: % change in metric from test set `base` to `other`, per tokenizer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    changes = []
    for (name, ts), row in rows.items():
        if ts != other or (b := rows.get((name, base))) is None:
            continue
        v, v0 = _value(row, metric), _value(b, metric)
        if v is not None and v0:
            changes.append((100 * (v - v0) / v0, name))
    if not changes:
        return None
    changes.sort()
    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(changes) + 1.2))
    names = [n for _, n in changes]
    ax.barh(names, [c for c, _ in changes], color=KIND_COLOURS["baseline"], height=0.6)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_xlabel(f"change in {metric.replace('_', ' ')} (%)")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=8, colors=TEXT_2)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


SUMMARY_COLUMNS = [
    ("tokenizer", "tokenizer"), ("vocab", "vocab_size"), ("test_set", "test_set"),
    ("fertility", "fertility"), ("fertility_rare", "fertility_rare"), ("pct_words_split", "multi_token_share"),
    ("chars_per_token", "chars_per_token"), ("boundary_P", "boundary_precision"),
    ("boundary_R", "boundary_recall"), ("boundary_F1", "boundary_f1"), ("F1_rare", "boundary_f1_rare"),
]  # fmt: skip


def summary_table(rows) -> str:
    """Markdown tables, one per test set, in the guide's column layout (latest row per tokenizer)."""

    def cell(row, col):
        v = row.get(col, "")
        if col == "multi_token_share" and v:
            return f"{100 * float(v):.1f}"
        if col in ("tokenizer", "test_set", "vocab_size") or not v:
            return v
        return f"{float(v):.3f}"

    def order(name):
        p = parse(name)
        return (0, "", 0, name) if p is None and name in ("word", "char", "letter") else (
            (2, name, 0, name) if p is None else (1, p.algorithm, list(KIND_COLOURS).index(p.kind), p.vocab))

    out = []
    for ts in sorted({ts for _, ts in rows}):
        names = sorted((n for n, t in rows if t == ts), key=order)
        out.append(f"### {ts}\n")
        out.append("| " + " | ".join(h for h, _ in SUMMARY_COLUMNS) + " |")
        out.append("|" + "---|" * len(SUMMARY_COLUMNS))
        for n in names:
            out.append("| " + " | ".join(cell(rows[(n, ts)], c) for _, c in SUMMARY_COLUMNS) + " |")
        out.append("")
    return "\n".join(out)
