from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_INVISIBLE_NOISE_RE = re.compile(r"[\u200b\ufeff\u00ad]")

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)


def normalize_text(text: str) -> str:
    """Normalize Unicode, punctuation, whitespace, and lowercase before tokenization.

    Steps:
    1. Strip invisible noise characters (zero-width space, BOM, soft hyphen)
       while preserving ZWNJ (U+200C) and ZWJ (U+200D) needed for Indic scripts.
    2. Apply NFKC Unicode normalization (canonical composition + compatibility folding).
    3. Normalize curly quotes, dashes, and ellipsis to ASCII equivalents.
    4. Lowercase all cased characters (affects Latin/English; leaves Indic scripts intact).
    5. Collapse whitespace runs to a single ASCII space and strip leading/trailing spaces.
    """
    text = _INVISIBLE_NOISE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_PUNCT_TRANSLATION)
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text
