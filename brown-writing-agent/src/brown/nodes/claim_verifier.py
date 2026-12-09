"""The claim verifier: a third agent that checks every factual claim in an article against the research.

Pipeline for one article:

1. ``ClaimExtractor`` (LLM) pulls out up to ``max_claims`` checkable factual claims.
2. ``ResearchIndex`` (BM25, no LLM) retrieves the top-k research chunks for each claim.
3. ``ClaimJudge`` (LLM) labels each claim supported / contradicted / not_found and quotes its evidence.
4. A deterministic quote check rejects any supported or contradicted verdict whose quote cannot be
   found in the research, so the judge cannot invent evidence.

Flagged claims become ``Review`` objects, so Brown's existing editor fixes them in the same loop as
the style reviews.
"""

from __future__ import annotations

import asyncio
import json
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from brown.entities.articles import Article
from brown.entities.claims import Claim, ClaimCheck, FactCheckReport, Judgement
from brown.entities.exceptions import InvalidOutputTypeException
from brown.entities.research import Research
from brown.grounding import EvidenceChunk, ResearchIndex, quote_in_research
from brown.models import FakeModel

from .base import Node, Toolkit


# Structured output of the extractor.
class ClaimsOutput(BaseModel):
    claims: list[Claim]


# Structured output of the judge.
class JudgementsOutput(BaseModel):
    judgements: list[Judgement]


class ClaimExtractor(Node):
    """Extract the checkable factual claims from an article."""

    system_prompt_template = """
You are a meticulous fact-checker. Extract the factual claims from the article below so each one can be
checked against the research the article was written from.

Extract a claim when it states something that is true or false in the world, for example:
- numbers, dates, versions, benchmarks, prices or limits;
- what a library, API, model, paper or company does, supports, introduced or recommends;
- who said, built or published something;
- cause-and-effect statements presented as fact.

Do NOT extract:
- opinions, advice, recommendations or the author's plans ("you should...", "I think...");
- definitions the article introduces for its own terms;
- statements about the article itself ("in this lesson we will...");
- code, unless the claim is about what the code's API does.

Rules:
- Rewrite each claim as one self-contained sentence (resolve "it", "this library", etc.).
- One fact per claim. Split compound sentences.
- Prefer the claims a reader would be most hurt by if they were wrong.
- Return at most {max_claims} claims, in the order they appear.
- Set location to the title of the section the claim appears in.

<article>
{article}
</article>
"""

    def __init__(self, article: Article, model: Runnable, max_claims: int = 30) -> None:
        self.article = article
        self.max_claims = max_claims
        super().__init__(model, toolkit=Toolkit(tools=[]))

    def _extend_model(self, model: Runnable) -> Runnable:
        model = cast(BaseChatModel, super()._extend_model(model))
        return model.with_structured_output(ClaimsOutput)

    async def ainvoke(self) -> list[Claim]:
        prompt = self.system_prompt_template.format(max_claims=self.max_claims, article=self.article.content)
        output = await self.model.ainvoke([{"role": "user", "content": self.build_user_input_content(inputs=[prompt])}])
        if not isinstance(output, ClaimsOutput):
            raise InvalidOutputTypeException(ClaimsOutput, type(output))
        return output.claims[: self.max_claims]

    def _set_default_model_mocked_responses(self, model: FakeModel) -> FakeModel:
        model.responses = [ClaimsOutput(claims=[Claim(text="Mocked claim.", location="Introduction")]).model_dump_json()]
        return model


class ClaimJudge(Node):
    """Judge a batch of claims, each against its own retrieved evidence."""

    system_prompt_template = """
You are a strict fact-checker. For every claim below you get the research evidence retrieved for it.
Judge each claim ONLY against its own evidence, never against your own knowledge.

Verdicts:
- supported: the evidence states the claim (paraphrase is fine, but every specific detail such as numbers,
  names and versions must match).
- contradicted: the evidence states something incompatible with the claim (a different number, name,
  version, behaviour or attribution).
- not_found: the evidence does not settle it. When in doubt between supported and not_found, choose not_found.

For supported and contradicted, copy into evidence_quote ONE sentence verbatim from the evidence (do not
paraphrase, do not fix typos) and set source_id to that evidence's source id. For not_found leave both empty.
Return exactly one judgement per claim_id.

{claims_with_evidence}
"""

    def __init__(self, batch: list[tuple[int, Claim, list[EvidenceChunk]]], model: Runnable) -> None:
        self.batch = batch
        super().__init__(model, toolkit=Toolkit(tools=[]))

    def _extend_model(self, model: Runnable) -> Runnable:
        model = cast(BaseChatModel, super()._extend_model(model))
        return model.with_structured_output(JudgementsOutput)

    def render_batch(self) -> str:
        blocks = []
        for claim_id, claim, evidence in self.batch:
            evidence_str = "\n".join(e.to_context() for e in evidence) or "<evidence>(nothing relevant retrieved)</evidence>"
            blocks.append(f'<claim claim_id="{claim_id}">\n{claim.text}\n{evidence_str}\n</claim>')
        return "\n\n".join(blocks)

    async def ainvoke(self) -> list[Judgement]:
        prompt = self.system_prompt_template.format(claims_with_evidence=self.render_batch())
        output = await self.model.ainvoke([{"role": "user", "content": self.build_user_input_content(inputs=[prompt])}])
        if not isinstance(output, JudgementsOutput):
            raise InvalidOutputTypeException(JudgementsOutput, type(output))
        return output.judgements

    def _set_default_model_mocked_responses(self, model: FakeModel) -> FakeModel:
        judgements = [Judgement(claim_id=claim_id, verdict="not_found") for claim_id, _, _ in self.batch]
        model.responses = [json.dumps(JudgementsOutput(judgements=judgements).model_dump(mode="json"))]
        return model


class ClaimVerifier:
    """Orchestrates extraction, retrieval, judging and the quote check for one article."""

    def __init__(
        self,
        research: Research,
        extractor_model: Runnable,
        judge_model: Runnable,
        *,
        max_claims: int = 30,
        top_k: int = 6,
        batch_size: int = 8,
        guideline: str | None = None,
        index: ResearchIndex | None = None,
    ) -> None:
        self.research = research
        # Facts the author put in the brief (worked examples, named tools) are legitimate sources too.
        # They are indexed as source "guideline" so they are not flagged as unsupported.
        self.evidence_text = research.content
        if guideline and guideline.strip():
            self.evidence_text += f"\n\n### Source [guideline]: article_guideline.md\n\n{guideline}"
        self.extractor_model = extractor_model
        self.judge_model = judge_model
        self.max_claims = max_claims
        self.top_k = top_k
        self.batch_size = batch_size
        self.index = index or ResearchIndex(self.evidence_text)

    async def extract(self, article: Article) -> list[Claim]:
        return await ClaimExtractor(article, self.extractor_model, max_claims=self.max_claims).ainvoke()

    async def check_claims(self, claims: list[Claim]) -> FactCheckReport:
        """Retrieve evidence for each claim, judge the claims in parallel batches, then verify quotes."""
        items = [(i, claim, [chunk for chunk, _ in self.index.search(claim.text, self.top_k)]) for i, claim in enumerate(claims)]
        batches = [items[i : i + self.batch_size] for i in range(0, len(items), self.batch_size)]
        results = await asyncio.gather(*(ClaimJudge(batch, self.judge_model).ainvoke() for batch in batches))
        judgements = {j.claim_id: j for batch in results for j in batch}

        checks = []
        for claim_id, claim, evidence in items:
            checks.append(self._finalise(claim_id, claim, evidence, judgements.get(claim_id)))
        return FactCheckReport(checks=checks)

    async def ainvoke(self, article: Article) -> FactCheckReport:
        claims = await self.extract(article)
        return await self.check_claims(claims)

    def _finalise(self, claim_id: int, claim: Claim, evidence: list[EvidenceChunk], judgement: Judgement | None) -> ClaimCheck:
        if judgement is None:
            return ClaimCheck(claim_id=claim_id, claim=claim, verdict="not_found", explanation="The judge returned no verdict.")

        urls = {c.source_id: c.source_url for c in evidence}
        check = ClaimCheck(
            claim_id=claim_id,
            claim=claim,
            verdict=judgement.verdict,
            judge_verdict=judgement.verdict,
            evidence_quote=judgement.evidence_quote,
            source_id=judgement.source_id,
            source_url=urls.get(judgement.source_id, ""),
            explanation=judgement.explanation,
        )
        if judgement.verdict in ("supported", "contradicted"):
            check.quote_verified = quote_in_research(judgement.evidence_quote, self.evidence_text)
            if not check.quote_verified:
                check.verdict = "not_found"
                check.explanation = f"Judge said {judgement.verdict}, but its quote is not in the research. " + judgement.explanation
        return check
