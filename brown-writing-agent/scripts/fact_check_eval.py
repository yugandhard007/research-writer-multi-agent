"""Evaluate the claim verifier on a hand-labelled claim set.

Each row of ``inputs/evals/fact_check/claims.jsonl`` is a claim about one lesson's research file,
labelled ``supported``, ``contradicted`` (a detail changed: number, name, default value) or
``not_found`` (plausible but absent from the research). Rows with a label other than not_found carry an
``evidence_anchor``: a span of the research that settles the claim, used to measure retrieval recall.

Verifiers:
- ``always_supported``: no verifier at all (what Brown did before). Flags nothing.
- ``lexical``: BM25 retrieval + word coverage threshold. No LLM, runs offline.
- ``llm``: the full ClaimVerifier (BM25 retrieval -> LLM judge -> quote check). Needs an API key and
  uses the models in ``CONFIG_FILE`` (``judge_claims`` node).

Usage:
    uv run python -m scripts.fact_check_eval --verifier lexical
    CONFIG_FILE=configs/gemini-flash.yaml uv run python -m scripts.fact_check_eval --verifier llm
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import click

from brown.grounding import ResearchIndex

LABELS = ("supported", "contradicted", "not_found")
ROOT = Path(__file__).resolve().parents[1]


def load_claims(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def retrieval_recall(rows: list[dict], indexes: dict[str, ResearchIndex], top_k: int) -> float:
    """Share of claims with an evidence anchor whose anchor lands in one of the top-k retrieved chunks."""
    hits = total = 0
    for row in rows:
        if not row["evidence_anchor"]:
            continue
        total += 1
        anchor = _squash(row["evidence_anchor"])
        chunks = indexes[row["lesson"]].search(row["claim"], top_k)
        hits += any(anchor in _squash(chunk.text) for chunk, _ in chunks)
    return hits / total if total else 0.0


def predict_lexical(rows: list[dict], indexes: dict[str, ResearchIndex], top_k: int, threshold: float) -> list[str]:
    preds = []
    for row in rows:
        index = indexes[row["lesson"]]
        best = max((index.coverage(row["claim"], chunk) for chunk, _ in index.search(row["claim"], top_k)), default=0.0)
        preds.append("supported" if best >= threshold else "not_found")
    return preds


async def predict_llm(rows: list[dict], research: dict[str, str], top_k: int, batch_size: int) -> tuple[list[str], list[str]]:
    """Run the real verifier. Returns (final verdicts, raw judge verdicts before the quote check)."""
    from brown.builders import build_model
    from brown.config_app import get_app_config
    from brown.entities.claims import Claim
    from brown.entities.research import Research
    from brown.nodes.claim_verifier import ClaimVerifier

    app_config = get_app_config()
    judge_model, _ = build_model(app_config, node="judge_claims")
    by_lesson: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_lesson[row["lesson"]].append(i)

    final = [""] * len(rows)
    raw = [""] * len(rows)
    for lesson, idxs in by_lesson.items():
        verifier = ClaimVerifier(Research(content=research[lesson]), judge_model, judge_model, top_k=top_k, batch_size=batch_size)
        claims = [Claim(text=rows[i]["claim"], location=lesson) for i in idxs]
        report = await verifier.check_claims(claims)
        for i, check in zip(idxs, report.checks):
            final[i] = check.verdict
            raw[i] = check.judge_verdict or check.verdict
    return final, raw


def score(labels: list[str], preds: list[str]) -> dict:
    """Three-class accuracy plus binary 'flag' metrics (positive = anything not supported)."""
    confusion = {g: Counter() for g in LABELS}
    for g, p in zip(labels, preds):
        confusion[g][p] += 1
    tp = sum(1 for g, p in zip(labels, preds) if g != "supported" and p != "supported")
    fp = sum(1 for g, p in zip(labels, preds) if g == "supported" and p != "supported")
    fn = sum(1 for g, p in zip(labels, preds) if g != "supported" and p == "supported")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n_contra = sum(1 for g in labels if g == "contradicted")
    return {
        "n": len(labels),
        "accuracy_3class": round(sum(g == p for g, p in zip(labels, preds)) / len(labels), 3),
        "flag_precision": round(precision, 3),
        "flag_recall": round(recall, 3),
        "flag_f1": round(f1, 3),
        "contradictions_caught": round(sum(1 for g, p in zip(labels, preds) if g == "contradicted" and p != "supported") / n_contra, 3)
        if n_contra
        else None,
        "supported_kept": round(
            sum(1 for g, p in zip(labels, preds) if g == "supported" and p == "supported") / labels.count("supported"), 3
        ),
        "confusion": {g: dict(confusion[g]) for g in LABELS},
    }


@click.command()
@click.option("--claims", "claims_path", type=click.Path(path_type=Path), default=ROOT / "inputs/evals/fact_check/claims.jsonl")
@click.option("--dataset-dir", type=click.Path(path_type=Path), default=ROOT / "inputs/evals/dataset/data")
@click.option("--verifier", type=click.Choice(["always_supported", "lexical", "llm", "all"]), default="all")
@click.option("--top-k", type=int, default=6)
@click.option("--threshold", type=float, default=0.75, help="Word-coverage threshold for the lexical verifier.")
@click.option("--batch-size", type=int, default=8)
@click.option("--out", type=click.Path(path_type=Path), default=ROOT / "outputs/fact_check_eval.json")
def main(claims_path: Path, dataset_dir: Path, verifier: str, top_k: int, threshold: float, batch_size: int, out: Path) -> None:
    rows = load_claims(claims_path)
    research = {lesson: (dataset_dir / lesson / "research.md").read_text(encoding="utf-8") for lesson in {r["lesson"] for r in rows}}
    indexes = {lesson: ResearchIndex(text) for lesson, text in research.items()}
    labels = [r["label"] for r in rows]

    results: dict = {
        "claims": len(rows),
        "label_counts": dict(Counter(labels)),
        "top_k": top_k,
        "research_chunks": {lesson: len(index) for lesson, index in indexes.items()},
        "retrieval_recall_at_k": round(retrieval_recall(rows, indexes, top_k), 3),
        "verifiers": {},
    }
    if verifier in ("always_supported", "all"):
        results["verifiers"]["always_supported"] = score(labels, ["supported"] * len(rows))
    if verifier in ("lexical", "all"):
        results["verifiers"][f"lexical@{threshold}"] = score(labels, predict_lexical(rows, indexes, top_k, threshold))
    if verifier in ("llm",):
        final, raw = asyncio.run(predict_llm(rows, research, top_k, batch_size))
        results["verifiers"]["llm_judge_raw"] = score(labels, raw)
        results["verifiers"]["llm_judge+quote_check"] = score(labels, final)
        results["llm_predictions"] = [{"id": r["id"], "label": r["label"], "raw": a, "final": b} for r, a, b in zip(rows, raw, final)]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    click.echo(f"Claims: {len(rows)} {dict(Counter(labels))} | retrieval recall@{top_k}: {results['retrieval_recall_at_k']:.0%}")
    click.echo(f"{'verifier':28} {'acc':>6} {'flag P':>7} {'flag R':>7} {'flag F1':>8} {'contra':>7} {'kept':>6}")
    for name, m in results["verifiers"].items():
        contra = f"{m['contradictions_caught']:.0%}" if m["contradictions_caught"] is not None else "-"
        click.echo(
            f"{name:28} {m['accuracy_3class']:>6.0%} {m['flag_precision']:>7.0%} {m['flag_recall']:>7.0%} "
            f"{m['flag_f1']:>8.2f} {contra:>7} {m['supported_kept']:>6.0%}"
        )
    click.echo(f"Saved {out}")


if __name__ == "__main__":
    main()
