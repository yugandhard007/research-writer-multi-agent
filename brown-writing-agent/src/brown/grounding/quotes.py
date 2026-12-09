"""Check that a quote the LLM judge cites as evidence really exists in the research.

LLM judges can hallucinate evidence too. A verdict of "supported" is only accepted when the quoted
span can be found in the research: exact match after normalisation, or a sliding-window match
where at least ``min_ratio`` of the quote's tokens appear in order-insensitive form inside a window
of the same length. Anything else is downgraded by the verifier.
"""

from __future__ import annotations

import re
from collections import Counter

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s.%-]")
_WORD = re.compile(r"\w+(?:[.\-%]\w+)*%?")


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _has_digit(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


def quote_in_research(quote: str, research: str, min_ratio: float = 0.85) -> bool:
    """True when ``quote`` (or a near-verbatim version of it) appears in ``research``.

    The fuzzy match tolerates small wording slips but never a changed number: every token with a
    digit in the quote must appear in the matching research window.
    """
    q = normalise(quote)
    if len(q) < 12:  # too short to be meaningful evidence
        return False
    r = normalise(research)
    if q in r:
        return True

    q_words = _WORD.findall(q)
    r_words = _WORD.findall(r)
    n = len(q_words)
    if n == 0 or len(r_words) < n:
        return False
    need = Counter(q_words)
    numbers = {w for w in q_words if _has_digit(w)}
    total = sum(need.values())

    def ok(window: Counter[str]) -> bool:
        return sum((need & window).values()) / total >= min_ratio and all(window[x] for x in numbers)

    window = Counter(r_words[:n])
    if ok(window):
        return True
    for i in range(n, len(r_words)):
        window[r_words[i]] += 1
        old = r_words[i - n]
        window[old] -= 1
        if window[old] == 0:
            del window[old]
        if (need[r_words[i]] or need[old]) and ok(window):
            return True
    return False
