"""Stand-alone fact-check: verify an existing article against its research, outside the generate loop."""

from pathlib import Path
from typing import cast

from brown.base import Loader
from brown.builders import build_loaders, build_model
from brown.config_app import AppConfig
from brown.entities.articles import Article
from brown.entities.claims import FactCheckReport
from brown.entities.guidelines import ArticleGuideline
from brown.entities.research import Research
from brown.nodes.claim_verifier import ClaimVerifier


async def fact_check_article(dir_path: Path, app_config: AppConfig) -> FactCheckReport:
    """Check ``article.md`` in ``dir_path`` against ``research.md`` and write ``fact_check.md`` / ``.json``.

    Returns:
        The fact-check report.
    """
    loaders = build_loaders(app_config)
    article = cast(Article, cast(Loader, loaders["article"]).load(working_uri=dir_path))
    research = cast(Research, cast(Loader, loaders["research"]).load(working_uri=dir_path))
    guideline = cast(ArticleGuideline, cast(Loader, loaders["article_guideline"]).load(working_uri=dir_path))

    extractor_model, _ = build_model(app_config, node="extract_claims")
    judge_model, _ = build_model(app_config, node="judge_claims")
    settings = app_config.fact_check
    verifier = ClaimVerifier(
        research=research,
        extractor_model=extractor_model,
        judge_model=judge_model,
        max_claims=settings.max_claims,
        top_k=settings.top_k,
        batch_size=settings.batch_size,
        guideline=guideline.content,
    )
    report = await verifier.ainvoke(article)

    (dir_path / "fact_check.md").write_text(report.to_markdown(), encoding="utf-8")
    (dir_path / "fact_check.json").write_text(report.to_json(), encoding="utf-8")
    return report
