"""Token counting and small text utilities.

The default tokenizer is a heuristic (about 4 characters per token). It is fast and
dependency-free, but it is only an estimate and can be off by 25% or more depending on the
model and the text. For hard limits, pass your provider's real tokenizer::

    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    agentos = AgentOS(tokenizer=lambda text: len(enc.encode(text)))
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable

Tokenizer = Callable[[str], int]

_STOPWORD_TEXT = (
    "a an and are as at be but by for from had has have how i if in into is it its of on or "
    "our so than that the their then there these they this to was we were what when where "
    "which who why will with you your did do does after before"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def approx_tokens(text: str) -> int:
    """Estimate token count as ceil(chars / 4). Empty text costs 0 tokens."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def words(text: str) -> list[str]:
    """Lowercase alphanumeric words of any script with stopwords removed."""
    # NFC, so that both forms of an accented letter give the same word. Combining marks,
    # such as the vowel signs of Hindi, are part of a word but are not alphanumeric.
    text = unicodedata.normalize("NFC", text.lower())
    spaced = "".join(
        ch if ch.isalnum() or unicodedata.category(ch).startswith("M") else " " for ch in text
    )
    return [w for w in spaced.split() if w not in _STOPWORDS and any(map(str.isalnum, w))]


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two sets (0.0 when either is empty)."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
