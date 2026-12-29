"""The gold set: file format, checks, sampling, annotator agreement and merging.

Format (data/gold/README.md has the full rules): one TSV per annotator, one word per row,

    word        surface         underlying        freq_band  source  annotator  note
    வீடுகளில்   வீடு|கள|ில்     வீடு+கள்+இல்      frequent   wiki    A

The surface pieces, joined, must equal the word exactly. That is what
tokenizers are scored against. The underlying column records the morphemes
as a linguist would write them, and is not scored.
"""

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tamiltok.metrics import cut_positions
from tamiltok.normalize import normalize

COLUMNS = ["word", "surface", "underlying", "freq_band", "source", "annotator", "note"]
SURFACE_SEP = "|"
UNDERLYING_SEP = "+"
PULLI = "\u0bcd"  # ்
BANDS = ("frequent", "mid", "rare")


# --- Rows and checks -------------------------------------------------------------


@dataclass
class Row:
    word: str
    surface: str = ""
    underlying: str = ""
    freq_band: str = ""
    source: str = ""
    annotator: str = ""
    note: str = ""
    where: str = ""  # "file:line", for messages

    @property
    def pieces(self) -> list[str]:
        """Surface pieces, normalized; empty if not annotated yet."""
        return split_surface(self.surface)

    @property
    def done(self) -> bool:
        return bool(self.surface.strip())

    def values(self) -> list[str]:
        return [getattr(self, c) for c in COLUMNS]


def split_surface(surface: str) -> list[str]:
    """ "வீடு | கள|ில்" -> ["வீடு", "கள", "ில்"]. Spaces around | are ignored."""
    if not surface.strip():
        return []
    return [normalize(p.strip()) for p in surface.split(SURFACE_SEP)]


def is_tamil_letter(ch: str) -> bool:
    """A Tamil base letter (vowel or consonant), not a vowel sign, pulli or digit."""
    return "\u0b85" <= ch <= "\u0bb9"


def check_row(row: Row) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one row. A row with no surface yet has neither."""
    errors: list[str] = []
    warnings: list[str] = []
    if not row.word:
        return ["empty word"], []
    if not row.done:
        return [], []
    pieces = row.pieces
    if any(not p for p in pieces):
        errors.append(f"empty piece in {row.surface!r} (doubled or trailing {SURFACE_SEP}?)")
    elif "".join(pieces) != row.word:
        errors.append(f"pieces join to {''.join(pieces)!r}, not {row.word!r}")
    for p in pieces:
        if p.startswith(PULLI):
            errors.append(f"piece {p!r} starts with ்: a cut can't separate a consonant from its pulli")
        elif p and not any(is_tamil_letter(ch) for ch in p):
            warnings.append(f"piece {p!r} has no Tamil letter")
    if not row.underlying.strip():
        warnings.append("underlying column is empty")
    return errors, warnings


def read_sheet(path: str | Path) -> list[Row]:
    """Read an annotation sheet or final gold file. The header names the columns."""
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        missing = {"word", "surface"} - set(header)
        if missing:
            raise ValueError(f"{path}: header lacks column(s) {', '.join(sorted(missing))}")
        for lineno, line in enumerate(f, 2):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            cells = dict(zip(header, line.split("\t")))
            row = Row(**{c: cells.get(c, "").strip() for c in COLUMNS}, where=f"{path.name}:{lineno}")
            row.word = normalize(row.word)
            rows.append(row)
    return rows


def write_sheet(path: str | Path, rows: Iterable[Row]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            f.write("\t".join(v.replace("\t", " ") for v in row.values()) + "\n")


def read_gold_rows(path: str | Path) -> list[Row]:
    """Read a final gold file as rows. Refuses unfinished or invalid rows."""
    rows = read_sheet(path)
    for row in rows:
        errors, _ = check_row(row)
        if not row.done:
            errors.append("no surface segmentation")
        if errors:
            raise ValueError(f"{row.where}: {'; '.join(errors)}")
    return rows


def read_gold(path: str | Path) -> list[tuple[str, list[str]]]:
    """Read a final gold file as (word, surface pieces). Refuses unfinished or invalid rows."""
    return [(row.word, row.pieces) for row in read_gold_rows(path)]


# --- Agreement -------------------------------------------------------------------


def cut_candidates(word: str) -> list[int]:
    """Positions where a cut is possible: every gap between code points except before ்."""
    return [i for i in range(1, len(word)) if word[i] != PULLI]


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two annotators' yes/no labels on the same items."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equally long, non-empty label lists")
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return math.nan if expected == 1 else (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Agreement:
    first: str
    second: str
    words: int
    exact: float  # share of words segmented identically
    f1: float  # boundary F1, treating either annotator as gold (F1 is symmetric)
    kappa: float  # over every possible cut position
    positions: int


def agreement(first: str, a: Mapping[str, list[str]], second: str, b: Mapping[str, list[str]]) -> Agreement:
    """Agreement between two annotators on the words both have segmented."""
    from tamiltok.metrics import boundary_prf

    common = sorted(set(a) & set(b))
    if not common:
        return Agreement(first, second, 0, math.nan, math.nan, math.nan, 0)
    cuts_a = [cut_positions(a[w]) for w in common]
    cuts_b = [cut_positions(b[w]) for w in common]
    labels_a, labels_b = [], []
    for w, ca, cb in zip(common, cuts_a, cuts_b):
        for i in cut_candidates(w):
            labels_a.append(i in ca)
            labels_b.append(i in cb)
    return Agreement(
        first,
        second,
        len(common),
        sum(ca == cb for ca, cb in zip(cuts_a, cuts_b)) / len(common),
        boundary_prf(cuts_b, cuts_a).f1,
        cohen_kappa(labels_a, labels_b) if labels_a else math.nan,
        len(labels_a),
    )


# --- Merging into the final gold set ---------------------------------------------


@dataclass
class Merged:
    rows: list[Row] = field(default_factory=list)
    disagreements: list[tuple[str, list[Row]]] = field(default_factory=list)  # word, the differing rows
    unresolved: list[str] = field(default_factory=list)


def merge(rows: Iterable[Row], adjudicated: Mapping[str, Row]) -> Merged:
    """One final row per word.

    A word done by one annotator keeps that row. A word done by several who
    agree on the surface keeps the first row, with all their names. A word
    where they disagree takes the row from `adjudicated`, or is unresolved.
    """
    by_word: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row.done:
            by_word[row.word].append(row)
    out = Merged()
    for word, versions in by_word.items():
        names = "+".join(sorted({r.annotator for r in versions}))
        if len({tuple(r.pieces) for r in versions}) > 1:
            out.disagreements.append((word, versions))
            if word not in adjudicated:
                out.unresolved.append(word)
                continue
            chosen = adjudicated[word]
        else:
            chosen = versions[0]
        out.rows.append(Row(**{**{c: getattr(chosen, c) for c in COLUMNS}, "annotator": names}))
    return out


# --- Sampling candidates ---------------------------------------------------------


def eligible(word: str) -> bool:
    """A word worth annotating: Tamil script only, no digits, at least two letters."""
    return all("\u0b80" <= ch <= "\u0bdf" for ch in word) and sum(map(is_tamil_letter, word)) >= 2


def frequency_bands(counts: Mapping[str, int], rare_min: int = 2, rare_below: int = 5) -> dict[str, list[str]]:
    """Split eligible words into frequency bands.

    frequent: the most common words that together make up half of all
    eligible running words. mid: the rest seen at least `rare_below` times.
    rare: seen `rare_min` to `rare_below - 1` times (the same "rare" as in
    evaluate.py; words seen once are left out because most are names and typos).
    """
    words = sorted((w for w in counts if eligible(w)), key=lambda w: (-counts[w], w))
    half = sum(counts[w] for w in words) / 2
    bands: dict[str, list[str]] = {b: [] for b in BANDS}
    running = 0
    for w in words:
        n = counts[w]
        if running < half:
            bands["frequent"].append(w)
        elif n >= rare_below:
            bands["mid"].append(w)
        elif n >= rare_min:
            bands["rare"].append(w)
        running += n
    return bands


def band_of(word: str, counts: Mapping[str, int], frequent: set[str], rare_below: int = 5) -> str:
    if word in frequent:
        return "frequent"
    return "mid" if counts.get(word, 0) >= rare_below else "rare"


def split_stratified(keys: Sequence[tuple[str, str]], rng: random.Random,
                     shares: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> list[str]:  # fmt: skip
    """Assign train/dev/test to items, separately within each group (e.g. band and source).

    `keys[i]` is the group of item i. Returns the split name of each item.
    """
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    out = [""] * len(keys)
    for k in sorted(groups):
        idx = groups[k]
        rng.shuffle(idx)
        n_train = round(len(idx) * shares[0])
        n_dev = round(len(idx) * shares[1])
        for j, i in enumerate(idx):
            out[i] = "train" if j < n_train else "dev" if j < n_train + n_dev else "test"
    return out


def summarize(rows: Iterable[Row]) -> Counter[str]:
    return Counter(("done" if r.done else "todo") for r in rows)
