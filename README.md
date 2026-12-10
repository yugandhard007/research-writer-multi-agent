# Research → Write → Verify: a fact-checked multi-agent blog writer

Three LLM agents, served over the Model Context Protocol (MCP), turn a short article brief into a researched,
reviewed and **fact-checked** technical article:

**Demo** (real offline evaluation, plus the recorded Gemini run results, about 31 s): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

- **Nova** (research) reads `article_guideline.md`, gathers sources (web search, scraped pages, GitHub repos,
  YouTube transcripts, local files), filters them and writes `research.md`.
- **Brown** (writing) drafts the article from the guideline and research, then reviews and edits it in a loop
  against the guideline and a set of writing profiles.
- **Claim verifier** (my addition) extracts every factual claim from each draft, retrieves evidence for it from
  the research, has an LLM judge label it *supported / contradicted / not found*, and rejects any verdict whose
  quoted evidence is not actually in the research. Contradicted and unsupported claims go back to Brown's editor
  as reviews, ahead of style comments.

```
article_guideline.md ─► Nova ─► research.md ─► Brown (draft ⇄ review/edit) ─► article.md + fact_check.md
                                                      ▲            │
                                                      └─ Verifier ◄┘
```

## Why the verifier

A writing agent paraphrases and compresses its research, and small details drift: a default value, an error
code, a version number. A style reviewer does not catch that, because the sentence still reads well. Before this
change, Brown had no step that compared the article with the research at all.

## Architecture

```mermaid
flowchart LR
    G[article_guideline.md] --> N[Nova research agent<br/>MCP server]
    N -->|search, scrape, select| R[research.md]
    G --> W
    R --> W[Brown: write draft]
    W --> A[article_00N.md]
    A --> RV[Brown: style review]
    A --> X[Claim extractor<br/>LLM, structured output]
    X --> B[BM25 retrieval<br/>top-6 research chunks per claim]
    R --> B
    B --> J[LLM judge<br/>supported / contradicted / not found + quote]
    J --> Q{Quote found<br/>in research?}
    Q -->|no| NF[downgrade to not found]
    Q -->|yes| V[keep verdict]
    NF --> FR[fact-check reviews]
    V --> FR
    FR --> E[Brown: edit]
    RV --> E
    E --> A
    A -->|final| F[article.md + fact_check.md]
```

Design choices:

| Decision | Why |
|---|---|
| Claim-level, three-way verdicts | Points the editor at the exact sentence, and separates "wrong" from "unsupported" (the same idea as FActScore and SAFE). |
| BM25 retrieval, no embeddings | Research files reach 500 KB. BM25 is deterministic, needs no network, and is testable offline. Recall@6 is 97% on the labelled set. |
| Judge sees only retrieved evidence | Stops the judge from "supporting" a claim from its own memory. |
| Deterministic quote check | Judges can invent evidence too. A supported or contradicted verdict is kept only if its quote is in the research, and a quote with a changed number never matches. |
| Flagged claims become `Review`s | Reuses Brown's existing editor. Factual reviews are placed first. |

## Results

Labelled claim set: 54 hand-written claims about three research files from the evaluation dataset
(20 supported, 14 contradicted by one changed detail, 20 plausible but absent). Each supported or contradicted
claim is anchored to the research span that settles it
([claims.jsonl](brown-writing-agent/inputs/evals/fact_check/claims.jsonl)).

| Verifier | 3-class accuracy | Flag precision | Flag recall | Contradictions caught | Supported claims kept |
|---|---|---|---|---|---|
| None (Brown before this change) | 37% | – | 0% | 0% | 100% |
| Lexical baseline (BM25 + word coverage ≥ 0.75) | 56% | 72% | 76% | 43% | 50% |
| LLM judge + quote check (Gemini Flash) | **100%** | **100%** | **100%** | **100%** | **100%** |

Retrieval recall (the settling span is in the top-k chunks): 71% at k=1, 91% at k=4, **97% at k=6**, 100% at k=8.
The lexical baseline shows why the judge has to be an LLM: "prompt injection is LLM01" and "prompt injection is
LLM07" share almost every word, so overlap alone cannot tell them apart without also rejecting half of the true
claims. The LLM judge got all 54 right, with the same result before and after the quote check. Treat that as
"the judge handles clear single-detail changes", not as a general accuracy figure: the claims are hand-written
and each one hinges on one detail. The next step is a harder set built from claims in real drafts (below).
Raw numbers: [docs/results](docs/results/).

### First real draft

On a real run (the context-engineering sample brief, Gemini Flash), the verifier extracted 25 claims from the
first draft: 5 supported by the research, 0 contradicted, 20 not found
([report](docs/results/first_draft_fact_check.json)). The 20 fell into three groups:

- **Invented specifics:** for a worked example about a headache, the writer added medical claims such as
  "rehydration alleviates symptoms within 30 to 180 minutes". None of the sources say this.
- **Background the writer added from its own knowledge:** dated history ("in 2022, AI applications were
  primarily stateless chatbots") and descriptions of LangGraph, Qdrant and Redis.
- **Facts that came from the brief, not the research:** the guideline itself asked for the headache example
  and named Opik and LangSmith.

The third group was a gap in the verifier: the author's brief is a legitimate source. The guideline is now
indexed as its own evidence source (`[guideline]`), so those claims can be supported, while the first two
groups are still sent back to the editor.

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/) and a `GOOGLE_API_KEY` (Gemini, from Google AI Studio; see the free-tier note below
for Brown and the verifier). Nova also needs `PPLX_API_KEY` (or `TAVILY_API_KEY` with
`WEB_SEARCH_PROVIDER=tavily`) and `FIRECRAWL_API_KEY`.

```bash
make install                       # uv sync in all five projects
make test                          # 257 Brown tests + 7 Nova tests, fake models, no keys needed
make fact-check-eval-offline       # labelled-set baselines, no keys needed
```

Create `.env` files from the `.env.example` next to each project, then:

```bash
# Write an article from existing research (Brown + verifier)
make brown-generate DIR_PATH=inputs/tests/00_sample_tiny

# Fact-check any article.md against its research.md
make brown-verify DIR_PATH=/absolute/path/to/folder

# Score the LLM verifier on the labelled claim set
make fact-check-eval

# Research + write in one go: start both agents, then the client
make nova-http      # terminal 1, http://localhost:8001/mcp
make brown-http     # terminal 2, http://localhost:8002/mcp
make client         # terminal 3
```

On the Gemini API free tier (about 20 requests per model per day) a full run with `gemini-flash.yaml` runs out of
quota. Use `CONFIG_FILE=configs/gemini-free-tier.yaml`: one review round, one judge call per fact-check, and the
cheap calls on Flash-Lite, about 10 to 12 requests per article.

`inputs/demo/llm-fact-checking/article_guideline.md` is a ready brief (an article about this very technique) to run
the full research → write → verify loop on. `.mcp.json` starts Nova and Brown over stdio for Claude Code,
Claude Desktop or Cursor.

Each generated folder ends up with `article_000.md … article.md`, a JSON fact-check report per version
(`article_000.fact_check.json`, …) and a readable `fact_check.md` for the final article.

## Project layout

```
├── nova-research-agent/       # Nova: MCP server with the research tools + terminal client
├── brown-writing-agent/       # Brown: LangGraph workflows, nodes, MCP server, evals
│   └── src/brown/
│       ├── grounding/         #   (new) research splitting, BM25 retrieval, quote check
│       ├── entities/claims.py #   (new) claims, verdicts, fact-check report
│       ├── nodes/claim_verifier.py   # (new) extractor, judge, verifier
│       └── workflows/         #   generate / edit workflows (+ new fact_check.py)
├── nova-brown-integration/    # composed MCP server + client for both agents
├── inputs/demo/               # (new) brief for the demo run
├── docs/results/              # (new) evaluation outputs
└── .github/workflows/ci.yml   # (new) tests, lint and offline eval on every push
```

## Stack

Python 3.12 / 3.14, LangGraph, LangChain, FastMCP, Gemini (google-genai), Pydantic, Opik (optional tracing),
Perplexity / Tavily / Firecrawl (Nova's research tools), pytest, ruff, uv, GitHub Actions.

## What I'd do next

- Try an NLI (entailment) model as a cheaper first-pass judge and send only uncertain claims to the LLM.
- Check code samples in articles by executing them, not only by quoting docs.
- Grow the labelled set with claims taken from real generated drafts (the 100% on hand-written claims needs a harder test).

## Credits and license

Nova and Brown started from an open-source Apache-2.0 workshop codebase (see `LICENSE` for the original
copyright notices). My work on top of it: the claim verifier and its integration into Brown's loop, the
grounding module, the labelled claim set and evaluation, the MCP tool and CLI command, a fix to the test setup
(27 of 225 tests failed on a clean checkout), the root Makefile and MCP config, the demo brief and CI.
The commit history separates the imported code from these changes.

Licensed under the Apache License 2.0.
