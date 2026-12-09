"""Tests for research splitting, chunking and BM25 retrieval."""

from brown.grounding.retrieval import ResearchIndex, chunk_text, split_sources, tokenize

RESEARCH = """# Research

## Research Results

### Source [1]: https://example.com/tools

Answer: LangChain recommends the `@tool` decorator for turning a Python function into a tool.
The decorator reads the function docstring as the tool description.

-----

### Source [2]: https://example.com/react

ReAct interleaves reasoning traces with actions. It was introduced by Yao et al. in 2022.

### Source [3]: https://example.com/pricing

The batch API costs 50% less than the synchronous API.
"""


def test_tokenize_drops_stop_words_and_keeps_versions() -> None:
    assert tokenize("The model is GPT-4o and costs 3.5 dollars") == ["model", "gpt-4o", "costs", "3.5", "dollars"]


def test_split_sources_reads_ids_and_urls() -> None:
    sources = split_sources(RESEARCH)
    ids = [s[0] for s in sources]
    assert ids == ["0", "1", "2", "3"]
    assert sources[1][1] == "https://example.com/tools"
    assert "ReAct interleaves" in sources[2][2]


def test_split_sources_without_headers_is_one_source() -> None:
    assert split_sources("just text") == [("0", "", "just text")]


def test_chunk_text_respects_max_words_and_drops_separators() -> None:
    text = "\n\n".join([" ".join(["word"] * 50)] * 5 + ["-----"])
    chunks = chunk_text(text, max_words=120, overlap_words=10)
    assert all(len(c.split()) <= 120 for c in chunks)
    assert not any(c == "-----" for c in chunks)
    assert len(chunks) >= 2


def test_chunk_text_hard_splits_long_paragraph() -> None:
    chunks = chunk_text(" ".join(f"w{i}" for i in range(500)), max_words=100, overlap_words=20)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert "w499" in chunks[-1]


def test_search_ranks_the_right_source_first() -> None:
    index = ResearchIndex(RESEARCH)
    top_chunk, score = index.search("Who introduced ReAct and when?", top_k=2)[0]
    assert top_chunk.source_id == "2"
    assert top_chunk.source_url == "https://example.com/react"
    assert score > 0


def test_search_drops_zero_score_chunks() -> None:
    index = ResearchIndex(RESEARCH)
    assert index.search("quantum chromodynamics", top_k=3) == []


def test_coverage() -> None:
    index = ResearchIndex(RESEARCH)
    chunk = index.search("batch API costs 50% less", top_k=1)[0][0]
    assert index.coverage("batch API costs less", chunk) == 1.0
    assert index.coverage("", chunk) == 0.0


def test_split_sources_accepts_named_source_ids() -> None:
    sources = split_sources("### Source [1]: a\n\nx\n\n### Source [guideline]: article_guideline.md\n\ny")
    assert [s[0] for s in sources] == ["1", "guideline"]
