# Changelog

All notable changes to **Hybrid RAG Eval** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.2.0] - 2026-12-24

### Added
- **Multi-View Dense Vector Retriever (`MultiViewVectorRetriever`)**: Fuses body, header (`title + section`), and entity/numeric semantic views with L2-normalized embeddings while keeping remote embedding backends to a single query call.
- **Maximal Marginal Relevance (MMR) Diversity Re-Ranking (`MMRDiversityReranker`)**: Configurable `use_mmr` and `mmr_lambda` across `Settings` (`RAG_USE_MMR`, `RAG_MMR_LAMBDA`), `QueryRequest`, `HybridRetriever.retrieve()`, and `eval/run_eval.py` to deduplicate near-duplicate chunks and improve context diversity.
- **N-way Reciprocal Rank Fusion (`ReciprocalRankFusion.fuse_many`)**: Extends configurable RRF (`k=60`) to arbitrary weighted ranked lists.
- **Strict Citation & Numeric Grounding Auditor (`CitationNumericAuditor`)**:
  - Verifies every factual claim sentence carries valid `[doc_id]` or `[doc_id#chunk_id]` citations.
  - Extracts and normalizes structured numeric figures (currencies `Rp`/`IDR`/`USD`/`EUR`/`$`/`€`/`£` with scale suffixes, percentages, ROAS/multipliers, ISO & slash dates, and numbers) and verifies every number against its cited source chunk(s).
  - Emits structured `GroundingViolation` (`UNSUPPORTED_NUMBER`, `INVALID_CITATION`, `UNCITED_CLAIM`) and per-claim `ClaimAudit` records alongside composite `faithfulness_score`, `citation_precision`, and `numeric_grounding_rate`.
- **Statistical Benchmark Suite & CI Quality Gates (`eval/run_eval.py`)**:
  - Adds `Precision@3`, `Precision@5`, `Citation Precision`, and `Numeric Grounding Rate` alongside `Recall@K`, `MRR@5`, `NDCG@5`, `Faithfulness`, and `Abstention Accuracy`.
  - Computes **Wilson 95% confidence intervals** for proportion metrics and deterministic **Bootstrap 95% confidence intervals** for graded ranking metrics (`MRR@5`, `NDCG@5`).
  - Generates both machine-readable JSON (`eval/latest_report.json`) and GitHub-flavored Markdown scorecards (`eval/latest_scorecard.md`).
  - Adds CLI CI quality gates (`--min-mrr`, `--min-grounding`, `--min-citation-precision`, `--min-recall`, `--min-faithfulness`, `--gate-mode`) returning exit code `1` on regression, wired directly into `.github/workflows/ci.yml`.
- **Expanded Pytest Suite**: Added unit and integration tests for N-way RRF, Multi-View retrieval, MMR deduplication, numeric hallucination detection, invalid/uncited claim auditing, Wilson/Bootstrap CIs, and CLI CI gate exit codes.

## [0.1.0] - 2026-06-15

### Added
- Initial production Hybrid RAG Engine with structure-aware Markdown/Text/PDF chunking, Okapi BM25 + Local SVD Dense retrieval, RRF (`k=60`), Cross-Signal Reranker, extractive-grounded synthesis + Ollama/Gemini/OpenAI adapters, automatic bilingual abstention, SQLite + NumPy persistence, FastAPI REST + SSE streaming, dark-mode Workbench UI, and baseline evaluation suite.
