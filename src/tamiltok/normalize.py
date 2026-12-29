"""Text normalization: the one cleaning function used everywhere.

Every piece of text that enters a tokenizer, for training or for use, goes
through normalize(). That way all tokenizers see exactly the same characters.
"""

import html
import re
import unicodedata

TAMIL_BLOCK = (0x0B80, 0x0BFF)

# Invisible characters to remove: zero-width non-joiner and joiner, soft hyphen,
# zero-width space, and the byte-order mark (which also shows up mid-text).
_INVISIBLE = dict.fromkeys(map(ord, "\u200c\u200d\u00ad\u200b\ufeff"))

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# Only things that look like real tags, so "a < b" in ordinary text survives.
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SPACES = re.compile(r"[^\S\n]+")  # any whitespace except newline
_NEWLINES = re.compile(r"\n{2,}")


def normalize(text: str) -> str:
    """Clean text: strip markup, remove invisible characters, apply NFC.

    Steps: remove HTML tags and decode entities such as &amp;, remove URLs and
    email addresses, remove invisible characters, apply Unicode NFC, then
    collapse whitespace.

    NFC runs after the removals because removing a character can bring two
    halves of a letter together (ெ + ZWJ + ா becomes ெ + ா), and NFC must see
    the result to combine them into one codepoint (ொ).

    Newlines are kept, one per line break, so callers can still split on them.
    Spaces and tabs inside a line become a single space, and each line is
    trimmed. Applying normalize() twice gives the same result as once.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HTML_COMMENT.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    text = html.unescape(text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.translate(_INVISIBLE)
    text = unicodedata.normalize("NFC", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _NEWLINES.sub("\n", text).strip("\n")


def _is_tamil(ch: str) -> bool:
    return TAMIL_BLOCK[0] <= ord(ch) <= TAMIL_BLOCK[1]


def tamil_ratio(line: str) -> float:
    """Return the share of letters in a line that are Tamil script (0.0 to 1.0).

    "Letters" means Unicode letters and combining marks, so Tamil vowel signs
    (which are marks, not letters) count. Digits, punctuation and spaces are
    ignored. A line with no letters at all returns 0.0.
    """
    letters = [ch for ch in line if unicodedata.category(ch)[0] in "LM"]
    if not letters:
        return 0.0
    return sum(map(_is_tamil, letters)) / len(letters)
