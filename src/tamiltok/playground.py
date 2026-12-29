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
from tamiltok.metrics import compression, fertility, strip_marker
from tamiltok.normalize import normalize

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

    def analyse(self, text: str) -> tuple[str, list[list]]:
        """Normalized text -> (HTML of chip rows, stats table rows)."""
        clean = normalize(text or "").replace("\n", " ")
        words = clean.split()
        if not words:
            return render([], [], 0), []
        counts = Counter(words)
        rows, table = [], []
        if self.segmenter is not None:
            morph = Row(f"Morphemes ({self.segmenter_name} segmenter)")
            for w in words:
                pieces = self.segmenter.segment(w)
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
            for w in words:
                row.chips += chips_for(segmented[w])
            row.tokens = sum(len(segmented[w]) for w in words)
            rows.append(row)
            table.append(_stats(slot.label, segmented, counts))
        for slot in self.commercial:
            if slot.tokenizer is not None:
                segmented = {w: slot.tokenizer.tokenize(w) for w in counts}
                table.append(_stats(slot.label, segmented, counts))
        return render(rows, words, len(clean)), table


def _stats(label: str, segmented: dict, counts: Counter) -> list:
    comp = compression(segmented, counts)
    tokens = sum(len(segmented[w]) * n for w, n in counts.items())
    return [label, tokens, round(fertility(segmented, counts), 2), round(comp.chars_per_token, 2)]


STATS_HEADERS = ["Tokenizer", "Tokens", "Tokens per word", "Characters per token"]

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
