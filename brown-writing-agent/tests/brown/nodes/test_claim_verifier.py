"""Tests for the claim verifier (extraction -> retrieval -> judging -> quote check) with fake models."""

import json

import pytest

from brown.entities.articles import Article
from brown.entities.claims import Claim, ClaimCheck, FactCheckReport, Judgement
from brown.entities.research import Research
from brown.models import FakeModel
from brown.nodes.claim_verifier import ClaimExtractor, ClaimJudge, ClaimsOutput, ClaimVerifier, JudgementsOutput

RESEARCH = Research(
    content="""### Source [1]: https://example.com/react

ReAct interleaves reasoning traces with task-specific actions. It was introduced by Yao et al. in 2022.

### Source [2]: https://example.com/batch

The batch API costs 50% less than the synchronous API and returns results within 24 hours.
"""
)

CLAIMS = [
    Claim(text="ReAct was introduced by Yao et al. in 2022.", location="Intro"),
    Claim(text="The batch API costs 80% less than the synchronous API.", location="Costs"),
    Claim(text="ReAct was designed at OpenAI.", location="Intro"),
    Claim(text="The batch API returns results within 24 hours.", location="Costs"),
]


def fake(output) -> FakeModel:
    return FakeModel(responses=[output.model_dump_json()])


def judge_output() -> JudgementsOutput:
    return JudgementsOutput(
        judgements=[
            Judgement(claim_id=0, verdict="supported", evidence_quote="It was introduced by Yao et al. in 2022.", source_id="1"),
            Judgement(
                claim_id=1,
                verdict="contradicted",
                evidence_quote="The batch API costs 50% less than the synchronous API",
                source_id="2",
            ),
            Judgement(claim_id=2, verdict="not_found"),
            # The judge "supports" claim 3 with a quote that is not in the research: must be downgraded.
            Judgement(claim_id=3, verdict="supported", evidence_quote="Batch jobs always finish within one hour.", source_id="2"),
        ]
    )


@pytest.mark.asyncio
async def test_extractor_returns_claims_and_caps_them() -> None:
    extractor = ClaimExtractor(Article(content="x"), fake(ClaimsOutput(claims=CLAIMS)), max_claims=2)
    claims = await extractor.ainvoke()
    assert [c.text for c in claims] == [c.text for c in CLAIMS[:2]]


@pytest.mark.asyncio
async def test_extractor_default_mock_response() -> None:
    claims = await ClaimExtractor(Article(content="x"), FakeModel(responses=[])).ainvoke()
    assert claims[0].text == "Mocked claim."


@pytest.mark.asyncio
async def test_judge_default_mock_marks_everything_not_found() -> None:
    judge = ClaimJudge([(0, CLAIMS[0], []), (1, CLAIMS[1], [])], FakeModel(responses=[]))
    judgements = await judge.ainvoke()
    assert [j.verdict for j in judgements] == ["not_found", "not_found"]


def test_judge_prompt_contains_each_claim_with_its_evidence() -> None:
    verifier = ClaimVerifier(RESEARCH, FakeModel(responses=[]), FakeModel(responses=[]))
    evidence = [c for c, _ in verifier.index.search(CLAIMS[0].text)]
    rendered = ClaimJudge([(7, CLAIMS[0], evidence)], FakeModel(responses=[])).render_batch()
    assert 'claim_id="7"' in rendered
    assert "Yao et al." in rendered
    assert 'source="[1] https://example.com/react"' in rendered


@pytest.mark.asyncio
async def test_verifier_end_to_end_with_quote_check() -> None:
    verifier = ClaimVerifier(RESEARCH, fake(ClaimsOutput(claims=CLAIMS)), fake(judge_output()), batch_size=10)
    report = await verifier.ainvoke(Article(content="irrelevant: the fake extractor returns fixed claims"))

    verdicts = [c.verdict for c in report.checks]
    assert verdicts == ["supported", "contradicted", "not_found", "not_found"]
    assert report.checks[0].quote_verified and report.checks[0].source_url == "https://example.com/react"
    assert report.checks[1].quote_verified
    # Overturned by the quote check:
    assert report.checks[3].judge_verdict == "supported" and not report.checks[3].quote_verified
    assert report.summary() == {
        "claims": 4,
        "supported": 1,
        "contradicted": 1,
        "not_found": 2,
        "grounded_rate": 0.25,
        "quotes_rejected": 1,
    }


@pytest.mark.asyncio
async def test_missing_judgement_defaults_to_not_found() -> None:
    partial = JudgementsOutput(judgements=[Judgement(claim_id=0, verdict="not_found")])
    verifier = ClaimVerifier(RESEARCH, fake(ClaimsOutput(claims=CLAIMS[:2])), fake(partial))
    report = await verifier.ainvoke(Article(content="x"))
    assert report.checks[1].verdict == "not_found"
    assert "no verdict" in report.checks[1].explanation


def test_report_reviews_put_contradictions_first_and_cap() -> None:
    report = FactCheckReport(
        checks=[
            ClaimCheck(claim_id=0, claim=CLAIMS[2], verdict="not_found"),
            ClaimCheck(claim_id=1, claim=CLAIMS[1], verdict="contradicted", evidence_quote="costs 50% less", source_id="2"),
            ClaimCheck(claim_id=2, claim=CLAIMS[0], verdict="supported"),
        ]
    )
    reviews = report.to_reviews(max_reviews=5)
    assert [r.profile for r in reviews] == ["factual_grounding", "factual_grounding"]
    assert "contradicts research source [2]" in reviews[0].comment
    assert "not backed by the research" in reviews[1].comment
    assert len(report.to_reviews(max_reviews=1)) == 1


def test_report_markdown_and_json() -> None:
    report = FactCheckReport(checks=[ClaimCheck(claim_id=0, claim=CLAIMS[0], verdict="supported", evidence_quote="a | b")])
    md = report.to_markdown()
    assert "Grounded rate: **100%**" in md and "a \\| b" in md
    assert json.loads(report.to_json())["summary"]["supported"] == 1


def test_empty_report_is_fully_grounded() -> None:
    assert FactCheckReport(checks=[]).grounded_rate == 1.0


def test_guideline_is_indexed_as_its_own_source() -> None:
    guideline = "Use this worked example: a customer asks how to stop a headache without medicine."
    verifier = ClaimVerifier(RESEARCH, FakeModel(responses=[]), FakeModel(responses=[]), guideline=guideline)
    top_chunk, _ = verifier.index.search("customer asks how to stop a headache", top_k=1)[0]
    assert top_chunk.source_id == "guideline"
    assert top_chunk.source_url == "article_guideline.md"


@pytest.mark.asyncio
async def test_quote_from_guideline_is_accepted() -> None:
    guideline = "Mention Opik or LangSmith for observability, such as evaluation and monitoring."
    claims = ClaimsOutput(claims=[Claim(text="Opik and LangSmith can be used for observability.", location="Tools")])
    judged = JudgementsOutput(
        judgements=[
            Judgement(
                claim_id=0,
                verdict="supported",
                evidence_quote="Opik or LangSmith for observability, such as evaluation and monitoring",
                source_id="guideline",
            )
        ]
    )
    verifier = ClaimVerifier(RESEARCH, fake(claims), fake(judged), guideline=guideline)
    report = await verifier.ainvoke(Article(content="x"))
    assert report.checks[0].verdict == "supported" and report.checks[0].quote_verified
    assert report.checks[0].source_url == "article_guideline.md"
