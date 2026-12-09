"""Integration test for the stand-alone fact-check workflow (fake models, offline)."""

from pathlib import Path

import pytest

from brown.config_app import AppConfig
from brown.workflows.fact_check import fact_check_article


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fact_check_article_writes_reports(workflow_dir: Path, integration_config: AppConfig) -> None:
    report = await fact_check_article(workflow_dir, integration_config)

    assert report.n_claims == 1  # the fake extractor returns one mocked claim
    assert report.checks[0].verdict == "not_found"
    assert (workflow_dir / "fact_check.md").read_text().startswith("# Fact-check report")
    assert '"summary"' in (workflow_dir / "fact_check.json").read_text()
