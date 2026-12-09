"""Lexical retrieval over the research file.

Nova writes ``research.md`` as a list of ``### Source [n]: <url>`` blocks. We split it into
sources, then into paragraph-sized chunks, and rank chunks for a claim with BM25. No embeddings
and no network: the index is cheap to build for every article and fully deterministic, which
keeps the verifier testable offline. The LLM judge only ever sees the top-k chunks, which keeps
its prompt small no matter how large the research is (research files in the dataset reach 500 KB).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

SOURCE_HEADER = re.compile(r"^#{2,4}\s*Source\s*\[([\w-]+)\]\s*:?\s*(.*)$", re.MULTILINE)
TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# Small English stop-word list: enough to keep BM25 focused on content words.
STOP_WORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its
    may more most of on or our so such than that the their them then there these they this to was we were what
    when where which while who will with would you your also not no only other over very""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stop words. Keeps numbers and dotted versions (``gpt-4o``, ``3.5``)."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP_WORDS]


@dataclass(frozen=True)
class EvidenceChunk:
    """A paragraph-sized piece of the research, tagged with the source it came from."""

    chunk_id: int
    source_id: str
    source_url: str
    text: str

    def to_context(self) -> str:
        return f'<evidence chunk_id="{self.chunk_id}" source="[{self.source_id}] {self.source_url}">\n{self.text}\n</evidence>'


def split_sources(research: str) -> list[tuple[str, str, str]]:
    """Split research into ``(source_id, source_url, body)``. Text before the first source is source ``0``."""
    matches = list(SOURCE_HEADER.finditer(research))
    if not matches:
        return [("0", "", research)]

    sources: list[tuple[str, str, str]] = []
    preamble = research[: matches[0].start()].strip()
    if preamble:
        sources.append(("0", "", preamble))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(research)
        sources.append((match.group(1), match.group(2).strip(), research[match.end() : end]))
    return sources


def chunk_text(text: str, max_words: int = 160, overlap_words: int = 30) -> list[str]:
    """Split text into paragraph-aligned chunks of at most ``max_words`` words, with a small overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and set(p.strip()) != {"-"}]
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        # Hard-split very long paragraphs.
        while len(words) > max_words:
            if current:
                chunks.append(" ".join(current))
                current = current[-overlap_words:] if overlap_words else []
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words - overlap_words :]
        if len(current) + len(words) > max_words and current:
            chunks.append(" ".join(current))
            current = current[-overlap_words:] if overlap_words else []
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


class ResearchIndex:
    """BM25 index over research chunks."""

    def __init__(self, research: str, *, max_words: int = 160, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks: list[EvidenceChunk] = []
        for source_id, url, body in split_sources(research):
            for text in chunk_text(body, max_words=max_words):
                self.chunks.append(EvidenceChunk(len(self.chunks), source_id, url, text))

        self._tokens = [tokenize(c.text) for c in self.chunks]
        self._tf = [Counter(t) for t in self._tokens]
        self._avg_len = (sum(len(t) for t in self._tokens) / len(self._tokens)) if self._tokens else 0.0
        df: Counter[str] = Counter()
        for tokens in self._tokens:
            df.update(set(tokens))
        n = len(self._tokens)
        self._idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}
        self.k1, self.b = k1, b

    def __len__(self) -> int:
        return len(self.chunks)

    def score(self, query: str) -> list[float]:
        """BM25 score of every chunk for the query."""
        q_terms = set(tokenize(query))
        scores = []
        for tf, tokens in zip(self._tf, self._tokens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * len(tokens) / (self._avg_len or 1))
            for term in q_terms:
                f = tf.get(term)
                if f:
                    s += self._idf[term] * f * (self.k1 + 1) / (f + norm)
            scores.append(s)
        return scores

    def search(self, query: str, top_k: int = 4) -> list[tuple[EvidenceChunk, float]]:
        """Top-k chunks for the query, best first. Chunks with zero score are dropped."""
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], scores[i]) for i in ranked if scores[i] > 0]

    def coverage(self, query: str, chunk: EvidenceChunk) -> float:
        """Share of the query's content words that appear in the chunk (0..1)."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        return len(q & set(tokenize(chunk.text))) / len(q)
