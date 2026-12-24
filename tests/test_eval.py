"""Unit tests for the evaluation benchmark, Wilson/Bootstrap 95% CIs, scorecards, and CI gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import run_eval  # noqa: E402
from hybrid_rag.schemas import EvalSummary, ModeEvalMetrics  # noqa: E402


def _make_summary(*, mrr: float = 0.95, grounding: float = 0.98, recall5: float = 0.96) -> EvalSummary:
    metrics = ModeEvalMetrics(
        mode="hybrid",
        recall_at_3=recall5,
        recall_at_5=recall5,
        precision_at_3=0.80,
        precision_at_5=0.85,
        mrr=mrr,
        ndcg_at_5=0.89,
        citation_precision=1.0,
        citation_faithfulness=0.99,
        numeric_grounding_rate=grounding,
        keyword_answer_recall=0.82,
        abstention_accuracy=0.97,
        abstention_precision=1.0,
        abstention_recall=1.0,
        latency_p50_ms=42.0,
        latency_p95_ms=75.0,
        recall_at_5_ci=run_eval.wilson_ci(25, 26),
        mrr_ci=run_eval.bootstrap_ci([1.0] * 25 + [0.5]),
        ndcg_at_5_ci=run_eval.bootstrap_ci([0.85, 0.90, 0.92]),
        citation_precision_ci=run_eval.wilson_ci(50, 50),
        numeric_grounding_ci=run_eval.wilson_ci(49, 50),
        abstention_accuracy_ci=run_eval.wilson_ci(31, 32),
    )
    return EvalSummary(
        total_queries=32,
        answerable_queries=26,
        unanswerable_queries=6,
        corpus_documents=6,
        corpus_chunks=55,
        modes={
            "bm25": metrics.model_copy(update={"mode": "bm25"}),
            "dense": metrics.model_copy(update={"mode": "dense"}),
            "hybrid": metrics,
        },
    )


def test_wilson_and_bootstrap_confidence_intervals() -> None:
    ci_full = run_eval.wilson_ci(26, 26)
    assert ci_full.method == "wilson"
    assert 0.85 < ci_full.low < 0.90
    assert ci_full.high == 1.0

    ci_half = run_eval.wilson_ci(50, 100)
    assert 0.39 < ci_half.low < 0.41
    assert 0.59 < ci_half.high < 0.61

    ci_empty = run_eval.wilson_ci(0, 0)
    assert ci_empty.low == 0.0 and ci_empty.high == 0.0

    b_ci = run_eval.bootstrap_ci([0.8, 0.9, 1.0, 0.85, 0.95])
    assert b_ci.method == "bootstrap"
    assert 0.80 <= b_ci.low <= b_ci.high <= 1.0


def test_precision_and_ndcg_metrics() -> None:
    retrieved = ["doc_a", "doc_b", "doc_a", "doc_c", "doc_a"]
    expected = {"doc_a"}
    assert run_eval.precision_at_k(retrieved, expected, 5) == 0.6
    assert run_eval.precision_at_k(retrieved, expected, 3) == 2.0 / 3.0
    assert run_eval.reciprocal_rank(retrieved, expected, k=5) == 1.0
    assert run_eval.reciprocal_rank(["doc_x", "doc_a"], expected, k=1) == 0.0
    assert 0.0 < run_eval.ndcg_at_k(retrieved, expected, 5, total_relevant_chunks=3) < 1.0


def test_ci_quality_gates_pass_and_fail(tmp_path: Path, monkeypatch) -> None:
    summary_good = _make_summary(mrr=0.95, grounding=0.98)
    passed, checks = run_eval.evaluate_quality_gates(
        summary_good,
        mode="hybrid",
        min_mrr=0.90,
        min_grounding=0.95,
    )
    assert passed is True
    assert len(checks) == 2
    assert all(c["passed"] for c in checks)

    summary_bad = _make_summary(mrr=0.82, grounding=0.70)
    passed_bad, checks_bad = run_eval.evaluate_quality_gates(
        summary_bad,
        mode="hybrid",
        min_mrr=0.90,
        min_grounding=0.95,
    )
    assert passed_bad is False
    assert all(not c["passed"] for c in checks_bad)

    # Test CLI main() exit codes without re-running full corpus benchmark
    async def _fake_run_benchmark(
        output_path: Path | None = None,
        markdown_path: Path | None = None,
        **kwargs: object,
    ) -> EvalSummary:
        if output_path:
            output_path.write_text(
                json.dumps(summary_good.model_dump(mode="json")), encoding="utf-8"
            )
        if markdown_path:
            markdown_path.write_text(
                run_eval.format_markdown_scorecard(summary_good), encoding="utf-8"
            )
        return summary_good

    monkeypatch.setattr(run_eval, "run_benchmark", _fake_run_benchmark)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "scorecard.md"

    rc_pass = run_eval.main(
        [
            "--output",
            str(out_json),
            "--markdown-out",
            str(out_md),
            "--min-mrr",
            "0.90",
            "--min-grounding",
            "0.95",
        ]
    )
    assert rc_pass == 0
    assert out_json.is_file()
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "CI Quality Gate Results" in md_text
    assert "**PASS**" in md_text

    # Now demand an impossible threshold -> exit code 1
    rc_fail = run_eval.main(
        [
            "--output",
            str(out_json),
            "--markdown-out",
            str(out_md),
            "--min-mrr",
            "0.99",
            "--min-grounding",
            "0.99",
        ]
    )
    assert rc_fail == 1
    assert "**FAIL**" in out_md.read_text(encoding="utf-8")
