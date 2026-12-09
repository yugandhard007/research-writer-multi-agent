## Global Context of the Article

LLM-written articles read fluently even when they are wrong. A writing agent that drafts from research
can still change a number, merge two sources, or add a "fact" that no source contains. This article explains
how to catch that before publishing: break the article into atomic claims, retrieve evidence for each claim
from the research, let a judge label every claim as supported, contradicted or not found, and refuse any
verdict whose quoted evidence cannot be found in the research. The audience is engineers who already build
RAG or agent pipelines and want a practical, measurable guardrail. Target length: about 1,800 words.

## Article Outline

1. **Section 1: Introduction** - Fluent is not the same as factual
2. **Section 2: Claim-level verification** - Why check claims, not whole documents
3. **Section 3: The pipeline** - Extract, retrieve, judge, verify the quote
4. **Section 4: Measuring the checker** - A labelled claim set and the numbers that matter
5. **Section 5: Conclusion** - Where the checker fits in an agent loop

## Section 1: Introduction

**Purpose:** Show the failure mode with one concrete example and why it matters for anything published.

**Key Points:**
- Writing agents paraphrase and compress research, and small details drift (numbers, defaults, names)
- A style reviewer does not catch these: the sentence still reads well
- The goal: every factual claim in the final article is traceable to a source

## Section 2: Claim-level verification

**Purpose:** Explain why atomic claims are the right unit, citing the research on long-form factuality.

**Key Points:**
- Document-level scores hide which sentence is wrong; claim-level checks point to the exact fix
- FActScore splits long-form text into atomic facts and scores the share supported by a knowledge source
- Search-augmented evaluation (SAFE) and Chain-of-Verification use the same idea with search and self-questioning
- Three verdicts instead of two: supported, contradicted, not found

## Section 3: The pipeline

**Purpose:** Walk through each stage with the design decision behind it. Include one Mermaid diagram of the pipeline.

**Key Points:**
- Claim extraction with structured output (one fact per claim, opinions excluded)
- Evidence retrieval with BM25 over the research sources: cheap, deterministic, keeps the judge prompt small
- The LLM judge sees only the retrieved evidence, never its own knowledge
- Quote verification: a verdict is accepted only if its quote exists in the research, and a changed number never matches
- Feeding flagged claims back to the editor as reviews, ahead of style comments

## Section 4: Measuring the checker

**Purpose:** Show how to evaluate a fact-checker honestly.

**Key Points:**
- Build a small labelled set: supported claims, claims with one changed detail, plausible claims that are absent
- Measure retrieval recall separately from judging accuracy
- Compare against a no-LLM baseline (word overlap) to show what the LLM judge adds
- Report flag precision and recall, and the share of contradictions caught

## Section 5: Conclusion

**Purpose:** Summarise and give the reader a checklist.

**Key Points:**
- Claim-level checks turn "is this article right?" into a list of specific fixes
- Keep the deterministic parts deterministic (retrieval, quote check) and test them
- Next steps: entailment models as a cheaper judge, checking code samples by running them

## Sources

- [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251)
- [Long-form factuality in large language models (SAFE)](https://arxiv.org/abs/2403.18802)
- [Chain-of-Verification Reduces Hallucination in Large Language Models](https://arxiv.org/abs/2309.11495)
- [RARR: Researching and Revising What Language Models Say, Using Language Models](https://arxiv.org/abs/2210.08726)
- [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
