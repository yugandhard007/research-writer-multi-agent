"""Tests for the fact-check eval: scoring maths and integrity of the labelled claim set."""

import re
from pathlib import Path

from scripts.fact_check_eval import ROOT, load_claims, score


def test_score_binary_and_three_class() -> None:
    labels = ["supported", "supported", "contradicted", "not_found"]
    preds = ["supported", "not_found", "contradicted", "supported"]
    m = score(labels, preds)
    assert m["accuracy_3class"] == 0.5
    assert m["flag_precision"] == 0.5  # 1 true flag out of 2 flags
    assert m["flag_recall"] == 0.5  # 1 of 2 bad claims flagged
    assert m["contradictions_caught"] == 1.0
    assert m["supported_kept"] == 0.5
    assert m["confusion"]["not_found"] == {"supported": 1}


def test_claim_set_is_well_formed() -> None:
    rows = load_claims(ROOT / "inputs/evals/fact_check/claims.jsonl")
    assert len(rows) >= 50
    assert {r["label"] for r in rows} == {"supported", "contradicted", "not_found"}
    for row in rows:
        research = (Path(ROOT) / "inputs/evals/dataset/data" / row["lesson"] / "research.md").read_text(encoding="utf-8")
        squashed = re.sub(r"\s+", " ", research)
        if row["label"] == "not_found":
            assert row["evidence_anchor"] == ""
        else:
            assert re.sub(r"\s+", " ", row["evidence_anchor"]) in squashed, row["id"]
