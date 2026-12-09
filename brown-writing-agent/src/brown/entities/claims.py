"""Claim-checking entities: the claims found in an article, the verdict for each, and the report."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from brown.entities.reviews import Review

Verdict = Literal["supported", "contradicted", "not_found"]


# A checkable factual statement from the article.
# (Comment instead of a docstring: this model is sent to the LLM as the structured-output schema.)
class Claim(BaseModel):
    text: str = Field(description="The claim, rewritten as one self-contained factual sentence.")
    location: str = Field(description="Where the claim appears in the article, e.g. the section title.")


# The judge's verdict for one claim, with the quoted evidence it relied on.
class Judgement(BaseModel):
    claim_id: int = Field(description="The id of the claim being judged.")
    verdict: Verdict = Field(
        description="supported: the evidence states it. contradicted: the evidence states something incompatible. "
        "not_found: the evidence does not say it either way."
    )
    evidence_quote: str = Field(
        default="",
        description="Verbatim sentence copied from the evidence that supports or contradicts the claim. Empty for not_found.",
    )
    source_id: str = Field(default="", description="The source id of the evidence chunk the quote comes from.")
    explanation: str = Field(default="", description="One short sentence explaining the verdict.")


class ClaimCheck(BaseModel):
    """The final result for one claim, after the quote has been checked against the research."""

    claim_id: int
    claim: Claim
    verdict: Verdict
    evidence_quote: str = ""
    source_id: str = ""
    source_url: str = ""
    explanation: str = ""
    quote_verified: bool = False
    judge_verdict: Verdict | None = Field(default=None, description="The judge's raw verdict, before the quote check.")


class FactCheckReport(BaseModel):
    """All claim checks for one article version, plus summary numbers."""

    checks: list[ClaimCheck]

    @property
    def n_claims(self) -> int:
        return len(self.checks)

    def count(self, verdict: Verdict) -> int:
        return sum(1 for c in self.checks if c.verdict == verdict)

    @property
    def flagged(self) -> list[ClaimCheck]:
        """Claims that need an edit: contradicted first, then not found."""
        order = {"contradicted": 0, "not_found": 1}
        return sorted((c for c in self.checks if c.verdict != "supported"), key=lambda c: order[c.verdict])

    @property
    def grounded_rate(self) -> float:
        """Share of claims supported by the research (1.0 when there are no claims)."""
        return self.count("supported") / self.n_claims if self.checks else 1.0

    def summary(self) -> dict[str, float | int]:
        return {
            "claims": self.n_claims,
            "supported": self.count("supported"),
            "contradicted": self.count("contradicted"),
            "not_found": self.count("not_found"),
            "grounded_rate": round(self.grounded_rate, 3),
            "quotes_rejected": sum(1 for c in self.checks if c.judge_verdict and c.judge_verdict != c.verdict),
        }

    def to_reviews(self, max_reviews: int) -> list[Review]:
        """Turn flagged claims into reviews the existing editor already knows how to act on."""
        reviews = []
        for check in self.flagged[:max_reviews]:
            if check.verdict == "contradicted":
                comment = (
                    f'The claim "{check.claim.text}" contradicts research source [{check.source_id}], which says: '
                    f'"{check.evidence_quote}". Correct the claim so it matches the research.'
                )
            else:
                comment = (
                    f'The claim "{check.claim.text}" is not backed by the research. Rewrite it so it only states what '
                    "the research supports, or remove it."
                )
            reviews.append(Review(profile="factual_grounding", location=check.claim.location, comment=comment))
        return reviews

    def to_json(self) -> str:
        return json.dumps({"summary": self.summary(), "checks": [c.model_dump(mode="json") for c in self.checks]}, indent=2)

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            "# Fact-check report",
            "",
            f"- Claims checked: **{s['claims']}**",
            f"- Supported: **{s['supported']}** · Contradicted: **{s['contradicted']}** · Not found: **{s['not_found']}**",
            f"- Grounded rate: **{s['grounded_rate']:.0%}**",
            f"- Judge verdicts overturned by the quote check: **{s['quotes_rejected']}**",
            "",
            "| # | Verdict | Claim | Evidence |",
            "|---|---|---|---|",
        ]
        for c in self.checks:
            evidence = f"[{c.source_id}] {c.evidence_quote}" if c.evidence_quote else "—"
            lines.append(f"| {c.claim_id} | {c.verdict} | {_cell(c.claim.text)} | {_cell(evidence)} |")
        return "\n".join(lines) + "\n"


def _cell(text: str, limit: int = 220) -> str:
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"
