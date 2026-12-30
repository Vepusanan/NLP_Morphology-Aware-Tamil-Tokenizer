"""The logic behind app/app.py: load the tokenizers once, tokenize text, render token chips and stats.

Units: a word is a space-separated chunk of the normalized input (punctuation
stays attached, as the tokenizers see it), and characters are Unicode code
points, as in metrics.py.
"""

import html
import time
from collections import Counter
from dataclasses import dataclass, field

from tamiltok import registry
from tamiltok.metrics import compression, cut_positions, fertility, strip_marker
from tamiltok.morph_tokenizer import _RUNS, _TAMIL_RUN
from tamiltok.normalize import normalize
from tamiltok.segmenter.base import PULLI
from tamiltok.segmenter.suffix import SUFFIXES

# Light tints of the palette's first four categorical hues. They only separate
# neighbouring tokens; they carry no meaning, and the legend says so.
TINTS = ("#cce3fd", "#fde0cf", "#c6efe3", "#fcebc0")
INK, INK_2, EDGE = "#1f1f1f", "#666666", "#d9d9d9"

EXAMPLES = [
    ("வீடுகளில் குழந்தைகள் விளையாடுகின்றன.", "Tamil: children play in the houses"),
    ("அவர்களுடைய பள்ளிக்கூடத்திலிருந்து மாணவர்கள் வந்தார்கள்.", "Tamil: long suffix chains"),
    ("2024-இல் Google நிறுவனம் புதிய AI மாடலை வெளியிட்டது.", "Tamil with English and numbers"),
    ("நீங்கள் எப்பிடி இருக்கிறியள்? எல்லாரும் சுகமோ?", "Sri Lankan Tamil: how are you all?"),
    ("நான் நாளைக்கு யாழ்ப்பாணத்துக்குப் போறன்.", "Sri Lankan Tamil: going to Jaffna tomorrow"),
    ("அவன் வடிவாக் கதைக்கிறான்.", "Sri Lankan Tamil: he speaks nicely"),
]


def lineup(segmenter: str, size: str = "16k") -> list[tuple[str, str]]:
    """(label, registry name) for the five tokenizers compared downstream."""
    return [
        ("SentencePiece BPE", f"bpe-{size}"),
        ("SentencePiece Unigram", f"unigram-{size}"),
        ("WordPiece", f"wordpiece-{size}"),
        (f"Morph-aware BPE ({segmenter})", f"morph-{segmenter}-bpe-{size}"),
        (f"Morph-aware Unigram ({segmenter})", f"morph-{segmenter}-unigram-{size}"),
    ]


COMMERCIAL = [("GPT-4o (o200k)", "ref-gpt4o"), ("GPT-4 (cl100k)", "ref-gpt4")]


@dataclass
class Slot:
    label: str
    name: str
    tokenizer: object | None = None
    error: str = ""


@dataclass
class Chip:
    text: str
    word_start: bool
    is_byte: bool = False


@dataclass
class Row:
    label: str
    chips: list[Chip] = field(default_factory=list)
    tokens: int = 0
    note: str = ""


def _load(label: str, name: str) -> Slot:
    try:
        return Slot(label, name, registry.load(name))
    except Exception as e:  # a missing model must not take the whole app down
        return Slot(label, name, None, f"{type(e).__name__}: {e}".splitlines()[0][:200])


def chips_for(pieces: list) -> list[Chip]:
    """One word's pieces as chips: text where a piece is whole characters, hex bytes where it isn't."""
    out: list[Chip] = []
    for i, p in enumerate(pieces):
        start = i == 0
        if isinstance(p, bytes):
            try:
                out.append(Chip(p.decode("utf-8") or "▁", start))  # b"" is a lone ▁ token
            except UnicodeDecodeError:
                out.append(Chip(" ".join(f"{b:02X}" for b in p), start, is_byte=True))
        else:
            out.append(Chip(strip_marker(p) or "▁", start))
    return out


class Playground:
    def __init__(self, segmenter: str = "suffix", size: str = "16k", log=print):
        started = time.time()
        self.segmenter_name = segmenter
        self.slots = [_load(label, name) for label, name in lineup(segmenter, size)]
        self.commercial = [_load(label, name) for label, name in COMMERCIAL]
        self.segmenter = None
        try:
            from tamiltok import segmenter as seg

            self.segmenter = seg.load(segmenter) if segmenter != "none" else None
        except Exception as e:
            self.segmenter_error = f"{type(e).__name__}: {e}"
        for s in self.slots + self.commercial:
            if s.error:
                log(f"not loaded: {s.name}: {s.error}")
        log(f"loaded {sum(s.tokenizer is not None for s in self.slots + self.commercial)} tokenizers "
            f"in {time.time() - started:.1f}s")  # fmt: skip

    def analyse(self, text: str) -> tuple[str, str, list[list]]:
        """Normalized text -> (HTML of chip rows, HTML of the explanation, stats table rows)."""
        clean = normalize(text or "").replace("\n", " ")
        words = clean.split()
        if not words:
            return render([], [], 0), "", []
        ours: dict[str, dict] = {}  # label -> {word: pieces}, for the explanation
        theirs: dict[str, int] = {}  # GPT label -> tokens
        counts = Counter(words)
        rows, table = [], []
        if self.segmenter is not None:
            morph = Row(f"Morphemes ({self.segmenter_name} segmenter)")
            for w in words:
                pieces = morphemes(self.segmenter, w)
                morph.chips += [Chip(p, i == 0) for i, p in enumerate(pieces)]
            morph.tokens = len(morph.chips)
            rows.append(morph)
        for slot in self.slots:
            row = Row(slot.label)
            if slot.tokenizer is None:
                row.note = "not available in this deployment"
                rows.append(row)
                continue
            segmented = {w: slot.tokenizer.tokenize(w) for w in counts}
            ours[slot.label] = segmented
            for w in words:
                row.chips += chips_for(segmented[w])
            row.tokens = sum(len(segmented[w]) for w in words)
            rows.append(row)
            table.append(_stats(slot.label, segmented, counts))
        for slot in self.commercial:
            if slot.tokenizer is not None:
                segmented = {w: slot.tokenizer.tokenize(w) for w in counts}
                theirs[slot.label] = sum(len(segmented[w]) * n for w, n in counts.items())
                table.append(_stats(slot.label, segmented, counts))
        morphs = {w: morphemes(self.segmenter, w) for w in counts} if self.segmenter is not None else {}
        note = explain(words, ours, theirs, morphs, self.segmenter_name)
        return render(rows, words, len(clean)), note, table


def _stats(label: str, segmented: dict, counts: Counter) -> list:
    comp = compression(segmented, counts)
    tokens = sum(len(segmented[w]) * n for w, n in counts.items())
    return [label, tokens, round(fertility(segmented, counts), 2), round(comp.chars_per_token, 2)]


STATS_HEADERS = ["Tokenizer", "Tokens", "Tokens per word", "Characters per token"]


def morphemes(segmenter, word: str) -> list[str]:
    """A space-separated chunk as the morph-aware tokenizers see it: Tamil runs split by the
    segmenter, everything else (punctuation, digits, Latin) as its own piece.
    "விளையாடுகின்றன." -> ["விளையாடு", "கின்றன", "."]."""
    out: list[str] = []
    for m in _RUNS.finditer(word):
        run = m.group()
        out += segmenter.segment(run) if _TAMIL_RUN.match(run) else [run]
    return out


GLOSSES = dict(SUFFIXES)
# Plain-English meaning of the grammar terms the suffix list uses.
PLAIN = {
    "plural": "more than one",
    "dative": "'to' or 'for'",
    "locative": "'in' or 'at'",
    "genitive": "'of'",
    "accusative": "marks the object",
    "instrumental": "'by' or 'with'",
    "sociative": "'with', 'together with'",
    "ablative": "'from'",
    "adverbial": "makes an adverb",
    "adjectival": "makes an adjective",
    "present": "is doing, now",
    "past": "did, in the past",
    "future": "will do",
    "passive": "is done to",
    "emphatic": "for emphasis",
    "question": "turns it into a question",
    "negative": "'not'",
    "verbal": "turns the verb into a noun",
}


def gloss(piece: str, first: bool) -> str:
    """What a morpheme means, as far as the suffix list knows."""
    if not _TAMIL_RUN.match(piece):
        return "not Tamil script: kept as one piece" if piece.strip(".,;:!?-()\"'") else "punctuation"
    if first:
        return "stem: the base word"
    g = GLOSSES.get(piece) or GLOSSES.get(piece + PULLI)  # கள, as written before a vowel sign, is கள்
    if g is None:
        return "ending"
    meaning = PLAIN.get(g.split()[0].strip(",'"))
    return f"{g}: {meaning}" if meaning else g


@dataclass
class Fit:
    matched: int = 0  # morpheme boundaries the tokenizer also cuts at
    missed: int = 0  # morpheme boundaries it doesn't cut at
    inside: int = 0  # cuts that fall inside a morpheme


def verdict(pieces: list, morphs: list[str]) -> str:
    """How one tokenizer's split of a word relates to its morphemes."""
    got, want = cut_positions(pieces), cut_positions(morphs)
    if got == want:
        return MATCH if want else WHOLE_OK
    if not got:
        return WHOLE
    if not got - want:
        return SOME
    if want and want <= got:
        return MATCH_PLUS
    return OTHER


MATCH = "matches the morphemes"
WHOLE_OK = "kept whole, as one morpheme"
MATCH_PLUS = "cuts at every morpheme boundary, plus inside a morpheme"
SOME = "cuts at some morpheme boundaries, not all"
WHOLE = "kept whole, though it has several morphemes"
OTHER = "cuts in other places than the morpheme boundaries"
VERDICTS = (MATCH, WHOLE_OK, MATCH_PLUS, SOME, WHOLE, OTHER)


def fit(segmented: dict, morphs: dict[str, list[str]], words: list[str]) -> Fit:
    f = Fit()
    for w in words:
        got, want = cut_positions(segmented[w]), cut_positions(morphs[w])
        f.matched += len(got & want)
        f.missed += len(want - got)
        f.inside += len(got - want)
    return f


def _fit_text(f: Fit, bounds: int) -> str:
    text = f"cuts at {f.matched} of {bounds} morpheme boundaries"
    if f.inside:
        text += f", and {f.inside} time{'s' if f.inside != 1 else ''} inside a morpheme"
    return text + "."


def _names(labels: list[str]) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


WHY = (
    "<details class='tt-why'><summary>Why do the rows differ?</summary>"
    "<p><b>Standard tokenizers</b> (SentencePiece, WordPiece) learn which letter sequences are frequent in "
    "their training text. Common words become one token; rarer words are cut wherever the statistics say, "
    "which can be in the middle of a morpheme.</p>"
    "<p><b>Morph-aware tokenizers</b> first cut each word at its morpheme boundaries, then learn pieces "
    "inside them. Their pieces follow Tamil grammar, often at the cost of a few more tokens.</p>"
    "<p><b>GPT tokenizers</b> were built mostly from English text. A Tamil letter is 3 bytes in UTF-8, and "
    "they often split those bytes apart, so Tamil text costs many more tokens.</p>"
    "<p><b>Why it matters:</b> fewer tokens means shorter, cheaper inputs for a model; pieces that match "
    "morphemes may help a model learn grammar. This project measures which matters more for Tamil.</p></details>"
)

MAX_WORDS = 10


def explain(words: list[str], ours: dict[str, dict], theirs: dict[str, int],
            morphs: dict[str, list[str]], segmenter_name: str) -> str:  # fmt: skip
    """A plain-language reading of the result: who is cheapest, who follows the morphemes, word by word."""
    if not ours:
        return ""
    e = html.escape
    tokens = {label: sum(len(seg[w]) for w in words) for label, seg in ours.items()}
    n = len(words)
    best = min(tokens.values())
    cheapest = [label for label, t in tokens.items() if t == best]
    most = max(tokens.values())
    parts = ["<div class='tt-explain'><h3>What this shows</h3>"]
    line = (f"<b>{e(_names(cheapest))}</b> {'needs' if len(cheapest) == 1 else 'need'} the fewest tokens: "
            f"<b>{best}</b> for {n} word{'s' if n != 1 else ''} ({best / n:.1f} per word).")  # fmt: skip
    if most > best:
        worst = [label for label, t in tokens.items() if t == most]
        line += f" {e(_names(worst))} {'needs' if len(worst) == 1 else 'need'} the most: {most}."
    else:
        line += " All five need the same number here."
    parts.append(f"<p>{line}</p>")

    if morphs:
        fits = {label: fit(seg, morphs, words) for label, seg in ours.items()}
        total = next(iter(fits.values()))
        bounds = total.matched + total.missed
        if bounds:
            ranked = sorted(fits.items(), key=lambda kv: (-kv[1].matched, kv[1].inside))
            items = "".join(f"<li><b>{e(label)}</b>: {_fit_text(f, bounds)}</li>" for label, f in ranked)
            parts.append(f"<p>The {e(segmenter_name)} segmenter finds <b>{bounds}</b> morpheme boundar"
                         f"{'y' if bounds == 1 else 'ies'} in this text (the grey row). How many each tokenizer "
                         f"also cuts at:</p><ul>{items}</ul>")  # fmt: skip
            top = ranked[0][1]
            closest = [label for label, f in ranked if (f.matched, f.inside) == (top.matched, top.inside)]
            if set(closest) & set(cheapest):
                both = [label for label in closest if label in cheapest]
                take = f"{e(_names(both))} {'is' if len(both) == 1 else 'are'} both the most compact and the closest to the morphemes here."
            else:
                extra = min(tokens[label] for label in closest) - best
                take = (f"{e(_names(closest))} {'follows' if len(closest) == 1 else 'follow'} the morphemes most closely, "
                        f"but {'needs' if len(closest) == 1 else 'need'} {extra} more token{'s' if extra != 1 else ''} than "
                        f"the most compact. That trade-off, shorter inputs against pieces that follow the grammar, "
                        "is what this project measures.")  # fmt: skip
            parts.append(f"<p class='tt-take'><b>In short:</b> {take}</p>")
        else:
            parts.append("<p>The segmenter finds no morpheme boundaries here: every word is a single morpheme.</p>")

    if theirs:
        gpt = "; ".join(f"{e(label)} needs {t}" for label, t in theirs.items())
        worst_gpt = max(theirs.values())
        parts.append(f"<p>For comparison, {gpt}: up to <b>{worst_gpt / best:.1f}×</b> as many as the cheapest "
                     "tokenizer here, because GPT tokenizers were built mostly from English.</p>")  # fmt: skip

    if morphs:
        unique = [w for w in dict.fromkeys(words) if _TAMIL_RUN.search(w)]
        parts.append(f"<h4>Word by word</h4><p class='tt-note'>The morphemes are how the {e(segmenter_name)} "
                     "segmenter reads each word. It is automatic, so it can be wrong.</p>")  # fmt: skip
        for w in unique[:MAX_WORDS]:
            ms = morphs[w]
            meaning = " + ".join(
                f"<span class='tt-m'>{e(m)}</span> <span class='tt-g'>({e(gloss(m, i == 0))})</span>"
                for i, m in enumerate(ms)
            )
            groups: dict[str, list[str]] = {}
            for label, seg in ours.items():
                shown = " · ".join(c.text for c in chips_for(seg[w]))
                groups.setdefault(verdict(seg[w], ms), []).append(f"{e(label)} <span class='tt-p'>{e(shown)}</span>")
            lis = "".join(f"<li><b>{e(k.capitalize())}:</b> {'; '.join(groups[k])}</li>" for k in VERDICTS if k in groups)
            parts.append(f"<div class='tt-word'><div><b class='tt-w'>{e(w)}</b> = {meaning}</div><ul>{lis}</ul></div>")
        if len(unique) > MAX_WORDS:
            parts.append(f"<p class='tt-note'>…and {len(unique) - MAX_WORDS} more words.</p>")
    parts.append(WHY + "</div>")
    return "".join(parts)

CSS = f"""
.tt-legend {{ font-size: 15px; line-height: 1.5; color: {INK}; margin: 4px 0 12px; }}
.tt-legend .tt-tok {{ font-size: 14px; }}
.tt-row {{ margin: 0 0 14px; }}
.tt-name {{ font-size: 13px; color: {INK_2}; margin-bottom: 4px; }}
.tt-name b {{ color: {INK}; font-weight: 600; }}
.tt-chips {{ display: flex; flex-wrap: wrap; gap: 3px; align-items: stretch; }}
.tt-tok {{ display: inline-block; padding: 3px 7px; border-radius: 4px; font-size: 18px; line-height: 1.4;
          color: {INK}; border: 1px solid rgba(0,0,0,0.08); border-left: 1px solid rgba(0,0,0,0.25); }}
.tt-start {{ border-left: 5px solid {INK}; margin-left: 8px; }}
.tt-chips .tt-start:first-child {{ margin-left: 0; }}
.tt-byte {{ font-family: ui-monospace, monospace; font-size: 12px; background: #ffffff !important;
           border-style: dashed; color: {INK_2}; }}
.tt-morph .tt-tok {{ background: #f3f3f3; }}
.tt-note {{ font-size: 13px; color: {INK_2}; font-style: italic; }}
.tt-explain {{ font-size: 15px; line-height: 1.55; color: {INK}; border-top: 1px solid {EDGE}; padding-top: 10px;
               margin-top: 6px; }}
.tt-explain h3 {{ font-size: 18px; margin: 4px 0 8px; }}
.tt-explain h4 {{ font-size: 16px; margin: 14px 0 4px; }}
.tt-explain ul {{ margin: 4px 0 8px 18px; padding: 0; }}
.tt-word {{ margin: 10px 0; padding: 8px 10px; background: #f7f7f7; border-radius: 6px; }}
.tt-w {{ font-size: 18px; }}
.tt-m {{ font-size: 17px; }}
.tt-g {{ color: {INK_2}; font-size: 13px; }}
.tt-p {{ color: {INK_2}; }}
.tt-take {{ background: #eef5fd; border-left: 4px solid #257de0; padding: 6px 10px; border-radius: 4px; }}
.tt-why summary {{ cursor: pointer; font-weight: 600; margin-top: 12px; }}
"""

LEGEND = (
    '<div class="tt-legend"><b>How to read this:</b> each box is one token. '
    f'<span class="tt-tok tt-start" style="background:{TINTS[0]}">thick</span> '
    "a thick left edge means a new word starts. "
    "Colours only tell neighbouring boxes apart; they mean nothing else. "
    '<span class="tt-tok tt-byte">E0 AE</span> dashed boxes are raw bytes: the tokenizer '
    "didn't know that character. Fewer boxes is cheaper; boxes that match the grey "
    "morpheme row follow Tamil grammar.</div>"
)


def render(rows: list[Row], words: list[str], n_chars: int) -> str:
    if not rows:
        return LEGEND + '<div class="tt-note">Type or paste Tamil text above, or pick an example.</div>'
    parts = [LEGEND]
    for r in rows:
        morph = r.label.startswith("Morphemes")
        head = f'<div class="tt-name"><b>{html.escape(r.label)}</b>'
        head += f" · {r.tokens} {'morphemes' if morph else 'tokens'}" if not r.note else ""
        head += "</div>"
        if r.note:
            parts.append(f'<div class="tt-row">{head}<div class="tt-note">{html.escape(r.note)}</div></div>')
            continue
        chips, colour = [], 0
        for c in r.chips:
            cls = "tt-tok" + (" tt-start" if c.word_start else "") + (" tt-byte" if c.is_byte else "")
            style = "" if c.is_byte or morph else f' style="background:{TINTS[colour % len(TINTS)]}"'
            colour += 1
            chips.append(f'<span class="{cls}"{style}>{html.escape(c.text)}</span>')
        parts.append(f'<div class="tt-row{" tt-morph" if morph else ""}">{head}'
                     f'<div class="tt-chips">{"".join(chips)}</div></div>')  # fmt: skip
    parts.append(f'<div class="tt-note">{len(words)} words, {n_chars} characters (Unicode code points) '
                 "after normalization.</div>")  # fmt: skip
    return "".join(parts)
