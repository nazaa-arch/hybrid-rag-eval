"""Automated Retrieval & Grounding Evaluation Suite comparing BM25, Dense, and Hybrid modes.

Includes:
- Retrieval metrics: Recall@3, Recall@5, Precision@3, Precision@5, MRR@5, NDCG@5
- Faithfulness & grounding metrics: Citation Precision, Numeric Grounding Rate, Citation Faithfulness
- Abstention metrics: Accuracy, Precision, Recall
- Statistical rigor: Wilson score 95% CIs (proportions) & deterministic Bootstrap 95% CIs
- Dual outputs: machine-readable JSON report + GitHub-flavored Markdown scorecard
- CI quality gates: --min-mrr, --min-grounding, --min-citation-precision, --min-recall, --min-faithfulness
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src/ is importable when running `python eval/run_eval.py` directly
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hybrid_rag.config import Settings  # noqa: E402
from hybrid_rag.engine import HybridRAGEngine  # noqa: E402
from hybrid_rag.schemas import (  # noqa: E402
    ConfidenceInterval,
    EvalSummary,
    ModeEvalMetrics,
    QueryRequest,
    RetrievalMode,
)

Z_95 = 1.959963984540054


def wilson_ci(successes: float, total: int, z: float = Z_95) -> ConfidenceInterval:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return ConfidenceInterval(low=0.0, high=0.0, method="wilson")
    p = max(0.0, min(1.0, float(successes) / float(total)))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    low = max(0.0, min(1.0, center - margin))
    high = max(0.0, min(1.0, center + margin))
    return ConfidenceInterval(low=round(low, 4), high=round(high, 4), method="wilson")


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Compute deterministic percentile bootstrap 95% CI for continuous [0, 1] metrics."""
    if not values:
        return ConfidenceInterval(low=0.0, high=0.0, method="bootstrap")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1 or float(np.ptp(arr)) == 0.0:
        v = round(max(0.0, min(1.0, float(arr[0]))), 4)
        return ConfidenceInterval(low=v, high=v, method="bootstrap")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[indices].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return ConfidenceInterval(
        low=round(max(0.0, min(1.0, low)), 4),
        high=round(max(0.0, min(1.0, high)), 4),
        method="bootstrap",
    )


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    """1.0 if any expected document appears in the top-k retrieved chunks, else 0.0."""
    if not expected_doc_ids or k <= 0:
        return 0.0
    top_docs = set(retrieved_doc_ids[:k])
    return 1.0 if (top_docs & expected_doc_ids) else 0.0


def precision_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved chunks belonging to an expected document."""
    if not expected_doc_ids or k <= 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    if not top_k:
        return 0.0
    relevant = sum(1 for doc_id in top_k if doc_id in expected_doc_ids)
    return relevant / float(k)


def reciprocal_rank(
    retrieved_doc_ids: list[str],
    expected_doc_ids: set[str],
    k: int | None = None,
) -> float:
    """1 / rank of the first retrieved chunk belonging to an expected document (within top-k)."""
    window = retrieved_doc_ids[:k] if k is not None else retrieved_doc_ids
    for rank, doc_id in enumerate(window, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_ids: set[str],
    k: int,
    total_relevant_chunks: int | None = None,
) -> float:
    """Standard chunk-level binary NDCG@k over the top-k retrieved chunks."""
    if not expected_doc_ids or k <= 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    relevances = [1.0 if doc_id in expected_doc_ids else 0.0 for doc_id in top_k]
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(relevances, start=1))

    ideal_k = min(k, total_relevant_chunks) if total_relevant_chunks is not None else k
    if ideal_k <= 0:
        return 0.0
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_k + 1))
    return dcg / idcg if idcg > 0 else 0.0


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of expected domain keywords present in the synthesized answer."""
    if not expected_keywords:
        return 1.0
    lower_ans = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lower_ans)
    return hits / len(expected_keywords)


def evaluate_quality_gates(
    summary: EvalSummary,
    *,
    mode: RetrievalMode = "hybrid",
    min_mrr: float | None = None,
    min_grounding: float | None = None,
    min_citation_precision: float | None = None,
    min_recall: float | None = None,
    min_faithfulness: float | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate configured CI quality gates against a benchmark mode."""
    metrics = summary.modes[mode]
    gates: list[tuple[str, float | None, float]] = [
        ("mrr", min_mrr, metrics.mrr),
        ("numeric_grounding_rate", min_grounding, metrics.numeric_grounding_rate),
        ("citation_precision", min_citation_precision, metrics.citation_precision),
        ("recall_at_5", min_recall, metrics.recall_at_5),
        ("citation_faithfulness", min_faithfulness, metrics.citation_faithfulness),
    ]
    checks: list[dict[str, Any]] = []
    all_passed = True
    for metric_name, threshold, actual in gates:
        if threshold is None:
            continue
        passed = actual >= threshold
        if not passed:
            all_passed = False
        checks.append(
            {
                "mode": mode,
                "metric": metric_name,
                "threshold": threshold,
                "actual": actual,
                "passed": passed,
            }
        )
    return all_passed, checks


async def run_benchmark(
    dataset_path: Path | None = None,
    corpus_dir: Path | None = None,
    output_path: Path | None = None,
    markdown_path: Path | None = None,
    *,
    use_env: bool = False,
    use_mmr: bool = False,
    mmr_lambda: float = 0.75,
) -> EvalSummary:
    """Run full benchmark across bm25, dense, and hybrid modes and save JSON + Markdown reports."""
    ds_path = dataset_path or (REPO_ROOT / "eval" / "qa_dataset.json")
    corp_dir = corpus_dir or (REPO_ROOT / "data" / "corpus")
    out_path = output_path or (REPO_ROOT / "eval" / "latest_report.json")
    md_path = markdown_path or (REPO_ROOT / "eval" / "latest_scorecard.md")

    dataset: list[dict[str, Any]] = json.loads(ds_path.read_text(encoding="utf-8"))

    # Use an isolated temporary index directory so eval never pollutes user runtime state
    with tempfile.TemporaryDirectory(prefix="hybrid_rag_eval_") as tmp_dir:
        if use_env:
            base_settings = Settings.from_env()
            settings = base_settings.model_copy(
                update={
                    "index_dir": Path(tmp_dir),
                    "corpus_dir": corp_dir,
                    "auto_load_corpus": False,
                    "use_mmr": use_mmr,
                    "mmr_lambda": mmr_lambda,
                }
            )
        else:
            settings = Settings(
                index_dir=Path(tmp_dir),
                corpus_dir=corp_dir,
                llm_provider="extractive-grounded",
                embedding_provider="local-svd",
                auto_load_corpus=False,
                use_mmr=use_mmr,
                mmr_lambda=mmr_lambda,
            )
        engine = HybridRAGEngine(settings=settings)
        engine.load_corpus_directory(corp_dir)
        doc_count, chunk_count = engine.counts()
        doc_chunk_counts = {d.doc_id: d.chunk_count for d in engine.list_documents()}

        modes: list[RetrievalMode] = ["bm25", "dense", "hybrid"]
        mode_summaries: dict[str, ModeEvalMetrics] = {}
        per_query_records: list[dict[str, Any]] = []

        for item in dataset:
            per_query_records.append(
                {
                    "id": item["id"],
                    "language": item["language"],
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "query": item["query"],
                    "expected_doc_ids": item["expected_doc_ids"],
                    "results": {},
                }
            )

        for mode in modes:
            r3_scores: list[float] = []
            r5_scores: list[float] = []
            p3_scores: list[float] = []
            p5_scores: list[float] = []
            mrr_scores: list[float] = []
            ndcg5_scores: list[float] = []
            faith_scores: list[float] = []
            cite_prec_scores: list[float] = []
            num_ground_scores: list[float] = []
            kw_scores: list[float] = []
            latencies_ms: list[float] = []

            total_valid_cites = 0
            total_emitted_cites = 0
            total_grounded_nums = 0
            total_checked_nums = 0

            tp_abstain = 0
            fp_abstain = 0
            tn_answer = 0
            fn_hallucinate = 0

            for q_idx, item in enumerate(dataset):
                resp = await engine.query(
                    QueryRequest(
                        query=item["query"],
                        mode=mode,
                        top_k=5,
                        use_mmr=use_mmr,
                        mmr_lambda=mmr_lambda,
                    )
                )
                latencies_ms.append(resp.latency.total_ms)
                retrieved_docs = [h.chunk.doc_id for h in resp.hits]
                expected_docs = set(item["expected_doc_ids"])

                if item["answerable"]:
                    r3 = recall_at_k(retrieved_docs, expected_docs, 3)
                    r5 = recall_at_k(retrieved_docs, expected_docs, 5)
                    p3 = precision_at_k(retrieved_docs, expected_docs, 3)
                    p5 = precision_at_k(retrieved_docs, expected_docs, 5)
                    rr = reciprocal_rank(retrieved_docs, expected_docs, k=5)
                    total_rel = sum(doc_chunk_counts.get(d, 0) for d in expected_docs)
                    ndcg = ndcg_at_k(
                        retrieved_docs, expected_docs, 5, total_relevant_chunks=total_rel
                    )
                    kw = (
                        0.0
                        if resp.abstained
                        else keyword_recall(resp.answer, item["expected_keywords"])
                    )

                    r3_scores.append(r3)
                    r5_scores.append(r5)
                    p3_scores.append(p3)
                    p5_scores.append(p5)
                    mrr_scores.append(rr)
                    ndcg5_scores.append(ndcg)
                    kw_scores.append(kw)

                    if resp.abstained:
                        fp_abstain += 1
                    else:
                        tn_answer += 1
                        faith_scores.append(resp.faithfulness_score)
                        cite_prec_scores.append(resp.citation_precision)
                        num_ground_scores.append(resp.numeric_grounding_rate)
                        for ca in resp.claim_audits:
                            total_emitted_cites += len(ca.cited_keys)
                            total_valid_cites += len(ca.valid_citations)
                            total_checked_nums += len(ca.extracted_numbers)
                            total_grounded_nums += len(ca.extracted_numbers) - len(
                                ca.unsupported_numbers
                            )
                else:
                    if resp.abstained:
                        tp_abstain += 1
                    else:
                        fn_hallucinate += 1

                per_query_records[q_idx]["results"][mode] = {
                    "top_docs": retrieved_docs[:5],
                    "abstained": resp.abstained,
                    "confidence_score": resp.confidence_score,
                    "faithfulness_score": resp.faithfulness_score,
                    "citation_precision": resp.citation_precision,
                    "numeric_grounding_rate": resp.numeric_grounding_rate,
                    "violations": [v.code for v in resp.violations],
                    "latency_ms": resp.latency.total_ms,
                }

            total_q = len(dataset)
            abstain_acc = (tp_abstain + tn_answer) / max(total_q, 1)
            abstain_prec = (
                tp_abstain / (tp_abstain + fp_abstain)
                if (tp_abstain + fp_abstain) > 0
                else 1.0
            )
            abstain_rec = (
                tp_abstain / (tp_abstain + fn_hallucinate)
                if (tp_abstain + fn_hallucinate) > 0
                else 1.0
            )

            cite_prec_val = (
                total_valid_cites / total_emitted_cites
                if total_emitted_cites > 0
                else (float(np.mean(cite_prec_scores)) if cite_prec_scores else 1.0)
            )
            num_ground_val = (
                total_grounded_nums / total_checked_nums
                if total_checked_nums > 0
                else (float(np.mean(num_ground_scores)) if num_ground_scores else 1.0)
            )

            lat_arr = np.asarray(latencies_ms, dtype=np.float64)
            mode_summaries[mode] = ModeEvalMetrics(
                mode=mode,
                recall_at_3=round(float(np.mean(r3_scores)) if r3_scores else 0.0, 4),
                recall_at_5=round(float(np.mean(r5_scores)) if r5_scores else 0.0, 4),
                precision_at_3=round(float(np.mean(p3_scores)) if p3_scores else 0.0, 4),
                precision_at_5=round(float(np.mean(p5_scores)) if p5_scores else 0.0, 4),
                mrr=round(float(np.mean(mrr_scores)) if mrr_scores else 0.0, 4),
                ndcg_at_5=round(float(np.mean(ndcg5_scores)) if ndcg5_scores else 0.0, 4),
                citation_precision=round(cite_prec_val, 4),
                citation_faithfulness=round(
                    float(np.mean(faith_scores)) if faith_scores else 0.0, 4
                ),
                numeric_grounding_rate=round(num_ground_val, 4),
                keyword_answer_recall=round(
                    float(np.mean(kw_scores)) if kw_scores else 0.0, 4
                ),
                abstention_accuracy=round(abstain_acc, 4),
                abstention_precision=round(abstain_prec, 4),
                abstention_recall=round(abstain_rec, 4),
                latency_p50_ms=round(float(np.percentile(lat_arr, 50)), 2),
                latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 2),
                recall_at_5_ci=wilson_ci(sum(r5_scores), len(r5_scores)),
                mrr_ci=bootstrap_ci(mrr_scores),
                ndcg_at_5_ci=bootstrap_ci(ndcg5_scores),
                citation_precision_ci=(
                    wilson_ci(total_valid_cites, total_emitted_cites)
                    if total_emitted_cites > 0
                    else wilson_ci(sum(cite_prec_scores), len(cite_prec_scores))
                ),
                numeric_grounding_ci=(
                    wilson_ci(total_grounded_nums, total_checked_nums)
                    if total_checked_nums > 0
                    else wilson_ci(sum(num_ground_scores), len(num_ground_scores))
                ),
                abstention_accuracy_ci=wilson_ci(tp_abstain + tn_answer, total_q),
            )

    answerable_cnt = sum(1 for item in dataset if item["answerable"])
    unanswerable_cnt = len(dataset) - answerable_cnt

    summary = EvalSummary(
        total_queries=len(dataset),
        answerable_queries=answerable_cnt,
        unanswerable_queries=unanswerable_cnt,
        corpus_documents=doc_count,
        corpus_chunks=chunk_count,
        modes=mode_summaries,
        per_query_results=per_query_records,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_markdown_scorecard(summary) + "\n", encoding="utf-8")
    return summary


def _fmt_pct_ci(val: float, ci: ConfidenceInterval | None) -> str:
    if ci is None:
        return f"{val * 100:.1f}%"
    return f"{val * 100:.1f}% [{ci.low * 100:.1f}–{ci.high * 100:.1f}%]"


def _fmt_dec_ci(val: float, ci: ConfidenceInterval | None) -> str:
    if ci is None:
        return f"{val:.3f}"
    return f"{val:.3f} [{ci.low:.3f}–{ci.high:.3f}]"


def format_markdown_scorecard(
    summary: EvalSummary,
    gate_checks: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Format a GitHub-flavored Markdown scorecard with 95% CIs and optional CI gate status."""
    lines = [
        f"### Hybrid RAG Eval Scorecard ({summary.total_queries} queries: "
        f"{summary.answerable_queries} answerable, {summary.unanswerable_queries} unanswerable | "
        f"{summary.corpus_documents} docs, {summary.corpus_chunks} chunks)",
        "",
        "#### Retrieval Metrics (95% CI: Wilson for Proportions, Bootstrap for Graded Ranks)",
        "",
        "| Mode | Recall@3 | Recall@5 (95% CI) | Precision@5 | MRR@5 (95% CI) | NDCG@5 (95% CI) | Latency p50 / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode_key in ("bm25", "dense", "hybrid"):
        m = summary.modes[mode_key]
        label = "**HYBRID (RRF+Rerank)**" if mode_key == "hybrid" else mode_key.upper()
        lines.append(
            f"| {label} | {m.recall_at_3 * 100:.1f}% | "
            f"{_fmt_pct_ci(m.recall_at_5, m.recall_at_5_ci)} | "
            f"{m.precision_at_5 * 100:.1f}% | "
            f"{_fmt_dec_ci(m.mrr, m.mrr_ci)} | "
            f"{_fmt_dec_ci(m.ndcg_at_5, m.ndcg_at_5_ci)} | "
            f"{m.latency_p50_ms:.2f} / {m.latency_p95_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "#### Faithfulness, Numeric Grounding & Abstention",
            "",
            "| Mode | Citation Precision (95% CI) | Numeric Grounding (95% CI) | Faithfulness | Keyword Recall | Abstention Acc (95% CI) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mode_key in ("bm25", "dense", "hybrid"):
        m = summary.modes[mode_key]
        label = "**HYBRID (RRF+Rerank)**" if mode_key == "hybrid" else mode_key.upper()
        lines.append(
            f"| {label} | {_fmt_pct_ci(m.citation_precision, m.citation_precision_ci)} | "
            f"{_fmt_pct_ci(m.numeric_grounding_rate, m.numeric_grounding_ci)} | "
            f"{m.citation_faithfulness * 100:.1f}% | "
            f"{m.keyword_answer_recall * 100:.1f}% | "
            f"{_fmt_pct_ci(m.abstention_accuracy, m.abstention_accuracy_ci)} |"
        )

    if gate_checks:
        lines.extend(
            [
                "",
                "#### CI Quality Gate Results",
                "",
                "| Mode | Metric | Actual | Threshold | Status |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for chk in gate_checks:
            status_str = "PASS" if chk["passed"] else "FAIL"
            lines.append(
                f"| {chk['mode']} | `{chk['metric']}` | {chk['actual']:.4f} | "
                f">= {chk['threshold']:.4f} | **{status_str}** |"
            )

    return "\n".join(lines)


def format_markdown_table(summary: EvalSummary) -> str:
    """Backward-compatible alias for `format_markdown_scorecard`."""
    return format_markdown_scorecard(summary)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the benchmark runner and CI quality gate."""
    parser = argparse.ArgumentParser(
        description="Run the Hybrid RAG Eval benchmark (BM25 vs Dense vs Hybrid) with CI quality gates."
    )
    parser.add_argument(
        "--use-env",
        action="store_true",
        help=(
            "Use RAG_LLM_PROVIDER / RAG_EMBEDDING_PROVIDER from .env / environment "
            "instead of the deterministic offline engine."
        ),
    )
    parser.add_argument(
        "--use-mmr",
        action="store_true",
        help="Enable Maximal Marginal Relevance (MMR) diversity re-ranking during evaluation.",
    )
    parser.add_argument(
        "--mmr-lambda",
        type=float,
        default=0.75,
        help="MMR relevance-diversity trade-off lambda in [0, 1] (default: 0.75).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "eval" / "latest_report.json",
        help="Path to write machine-readable JSON benchmark report.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=REPO_ROOT / "eval" / "latest_scorecard.md",
        help="Path to write Markdown scorecard report.",
    )
    parser.add_argument(
        "--gate-mode",
        choices=["bm25", "dense", "hybrid"],
        default="hybrid",
        help="Retrieval mode evaluated by CI quality gates (default: hybrid).",
    )
    parser.add_argument(
        "--min-mrr",
        type=float,
        default=None,
        help="Minimum required MRR@5 for CI quality gate (exit 1 if below).",
    )
    parser.add_argument(
        "--min-grounding",
        type=float,
        default=None,
        help="Minimum required numeric grounding rate in [0, 1] for CI quality gate (exit 1 if below).",
    )
    parser.add_argument(
        "--min-citation-precision",
        type=float,
        default=None,
        help="Minimum required citation precision in [0, 1] for CI quality gate (exit 1 if below).",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Minimum required Recall@5 in [0, 1] for CI quality gate (exit 1 if below).",
    )
    parser.add_argument(
        "--min-faithfulness",
        type=float,
        default=None,
        help="Minimum required citation faithfulness in [0, 1] for CI quality gate (exit 1 if below).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = asyncio.run(
        run_benchmark(
            output_path=args.output,
            markdown_path=args.markdown_out,
            use_env=args.use_env,
            use_mmr=args.use_mmr,
            mmr_lambda=args.mmr_lambda,
        )
    )
    passed, gate_checks = evaluate_quality_gates(
        summary,
        mode=args.gate_mode,
        min_mrr=args.min_mrr,
        min_grounding=args.min_grounding,
        min_citation_precision=args.min_citation_precision,
        min_recall=args.min_recall,
        min_faithfulness=args.min_faithfulness,
    )
    scorecard = format_markdown_scorecard(summary, gate_checks=gate_checks or None)
    if gate_checks:
        args.markdown_out.write_text(scorecard + "\n", encoding="utf-8")

    print(scorecard)
    print(f"\nSaved JSON report      -> {args.output}")
    print(f"Saved Markdown report  -> {args.markdown_out}")

    if not passed:
        failed = [c for c in gate_checks if not c["passed"]]
        print("\nCI QUALITY GATE FAILED:", file=sys.stderr)
        for chk in failed:
            print(
                f"  - [{chk['mode']}] {chk['metric']} = {chk['actual']:.4f} < {chk['threshold']:.4f}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
