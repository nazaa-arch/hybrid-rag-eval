# Hybrid RAG Eval

Production-grade **Hybrid Retrieval-Augmented Generation (RAG) & Automated Evaluation Engine** featuring **Okapi BM25 + Multi-View Dense Vector search**, **Reciprocal Rank Fusion (RRF, `k=60`)**, **Cross-Signal Reranking**, **Maximal Marginal Relevance (MMR) diversity re-ranking**, a **strict Citation & Numeric Grounding Auditor** (`UNSUPPORTED_NUMBER`, `INVALID_CITATION`, `UNCITED_CLAIM`), **automatic bilingual abstention**, **Server-Sent Events (SSE) streaming**, a built-in dark-mode **RAG Workbench UI**, and a **statistical benchmark suite with Wilson/Bootstrap 95% CIs and CI quality gates**.

Runs **100% offline out-of-the-box** with zero paid API keys required, while providing clean pluggable adapters for **Ollama**, **Google Gemini**, and **OpenAI** via environment variables.

---

## Architecture

```mermaid
flowchart TD
    A["Documents (.md / .txt / .pdf)"] --> B["Structure-Aware Recursive Chunker"]
    B --> C["SQLite + NumPy Persistent Store"]
    C --> D["Okapi BM25 Retriever (ID/EN Tokenizer)"]
    C --> E["Multi-View Vector Retriever (Body + Header + Entity Views)"]
    Q["User Query (ID / EN)"] --> D
    Q --> E
    D --> F["Reciprocal Rank Fusion (RRF, configurable k=60)"]
    E --> F
    F --> G["Cross-Signal Reranker + Optional MMR Diversity Re-Ranking"]
    G --> H{"Confidence & Abstention Gate"}
    H -- "Below Threshold" --> I["Explicit Bilingual Abstention (Zero Hallucination)"]
    H -- "Sufficient Evidence" --> J["Pluggable Answer Synthesizer (Extractive-Grounded / Ollama / Gemini / OpenAI)"]
    J --> K["Strict Citation & Numeric Grounding Auditor (UNSUPPORTED_NUMBER / INVALID_CITATION / UNCITED_CLAIM)"]
    K --> L["FastAPI REST + SSE Stream + Dark-Mode Workbench UI + CI Quality Gates"]
```

---

## Key Features

- **Structure-Aware Recursive Chunker (`chunking.py`)**: Parses `.md`, `.txt`, and `.pdf` (via PyMuPDF with `pypdf` fallback), preserving hierarchical Markdown heading breadcrumbs (`Section > Subsection`), page numbers, character offsets, and word-boundary overlap.
- **Expert Hybrid Retrieval Engine (`retrieval.py`)**:
  - **Okapi BM25 (`k1=1.5, b=0.75`)** with bilingual Indonesian/English tokenization, colloquial slang normalization (`yg -> yang`, `dgn -> dengan`, `perlindungan -> pelindungan`), and Lucene-style non-negative IDF.
  - **Multi-View Dense Vector Retriever (`MultiViewVectorRetriever`)**: Fuses body (word + `char_wb` TF-IDF + `TruncatedSVD` or remote `Ollama`/`Gemini`/`OpenAI` embeddings), header (`title + section`), and entity/numeric views for sharper structural and numeric recall.
  - **Configurable Reciprocal Rank Fusion (`ReciprocalRankFusion`, `k=60`)**: Supports 2-way and general N-way weighted rank fusion (`fuse_many`) while retaining full per-retriever rank explainability.
  - **Cross-Signal Reranker + MMR Diversity (`MMRDiversityReranker`)**: Scores candidates across 6 interpretable signals (`rrf_norm`, IDF-weighted `term_coverage`, `dense_sim`, `phrase_boost`, `title_section_match`, `proximity`) and optionally applies Maximal Marginal Relevance (`use_mmr`, `mmr_lambda`) to demote near-duplicate chunks.
- **Strict Citation & Numeric Grounding Auditor (`grounding.py`)**:
  - Audits every claim sentence for valid `[doc_id]` or `[doc_id#chunk_id]` citations and flags `UNCITED_CLAIM` and `INVALID_CITATION`.
  - Extracts and normalizes structured numeric figures — **currencies** (`Rp`, `IDR`, `USD`, `EUR`, `$`, `€`, `£` with `k`/`m`/`jt`/`miliar` scale suffixes), **percentages** (`%`, `persen`, `percent`), **ROAS / multipliers** (`4.2x`, `3x24`), **dates** (`YYYY-MM-DD`, `DD/MM/YYYY`), and plain numbers — and flags any ungrounded figure as `UNSUPPORTED_NUMBER`.
  - Computes composite `faithfulness_score`, `citation_precision`, `numeric_grounding_rate`, structured `violations`, and per-claim `claim_audits`.
  - Automatically abstains in Indonesian or English when evidence confidence falls below threshold.
- **Statistical Benchmark & CI Quality Gates (`eval/run_eval.py`)**:
  - Evaluates `Recall@3`, `Recall@5`, `Precision@3`, `Precision@5`, `MRR@5`, `NDCG@5`, `Citation Precision`, `Numeric Grounding Rate`, `Citation Faithfulness`, and `Abstention Accuracy` with **Wilson 95% CIs** (proportions) and **Bootstrap 95% CIs** (graded ranks).
  - Exports machine-readable JSON (`eval/latest_report.json`) and Markdown scorecards (`eval/latest_scorecard.md`).
  - Enforces CLI CI quality gates (`--min-mrr`, `--min-grounding`, `--min-citation-precision`, `--min-recall`, `--min-faithfulness`) with exit code `1` on threshold failure.
- **Persistent SQLite + NumPy Store (`store.py`)** & **Interactive Dark-Mode RAG Workbench (`GET /`)**: Atomic upserts, SHA-256 hashing, `.npz` vector artifacts, live SSE streaming, clickable citations, and `.md`/`.txt`/`.pdf` uploads.

---

## Measured Benchmark Results (`eval/run_eval.py`)

Evaluated on [`eval/qa_dataset.json`](eval/qa_dataset.json) (**32 curated bilingual queries**: 26 answerable across 6 Indonesian & English enterprise documents + 6 unanswerable out-of-domain queries; **6 documents, 55 chunks**) using the **deterministic offline engine (`extractive-grounded` + `local-svd` Multi-View)**:

### Retrieval Metrics (95% CI: Wilson for Proportions, Bootstrap for Graded Ranks)

| Mode | Recall@3 | Recall@5 (95% CI) | Precision@5 | MRR@5 (95% CI) | NDCG@5 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 | 100.0% | 100.0% [87.1–100.0%] | 83.1% | 1.000 [1.000–1.000] | 0.870 [0.805–0.928] |
| DENSE | 100.0% | 100.0% [87.1–100.0%] | 83.9% | 1.000 [1.000–1.000] | 0.875 [0.801–0.942] |
| **HYBRID (RRF+Rerank)** | **100.0%** | **100.0% [87.1–100.0%]** | **85.4%** | **1.000 [1.000–1.000]** | **0.890 [0.836–0.938]** |

### Faithfulness, Numeric Grounding & Abstention

| Mode | Citation Precision (95% CI) | Numeric Grounding (95% CI) | Faithfulness | Keyword Recall | Abstention Acc (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 | 100.0% [96.3–100.0%] | 100.0% [95.5–100.0%] | 100.0% | 80.1% | 96.9% [84.3–99.5%] |
| DENSE | 100.0% [96.3–100.0%] | 100.0% [95.4–100.0%] | 100.0% | 82.0% | 96.9% [84.3–99.5%] |
| **HYBRID (RRF+Rerank)** | **100.0% [96.3–100.0%]** | **100.0% [95.7–100.0%]** | **100.0%** | **82.0%** | **96.9% [84.3–99.5%]** |

> **Methodology Note**: Document-level `Recall@5`/`MRR@5` saturate on this 6-document curated corpus, so chunk-level **Precision@5** (`Hybrid 85.4% > Dense 83.9% > BM25 83.1%`) and **NDCG@5** (`Hybrid 0.890 > Dense 0.875 > BM25 0.870`) capture the multi-view + RRF + cross-signal ranking gain. Under generative LLMs (`ollama`, `gemini`, `openai`), the strict auditor actively catches paraphrased numeric hallucinations (`UNSUPPORTED_NUMBER`) and invalid/missing citations.

Reproduce offline (CI default), enforce CI quality gates, or benchmark a live provider:

```bash
# Deterministic offline benchmark + CI quality gate (exits 1 on regression)
python eval/run_eval.py --min-mrr 0.90 --min-grounding 0.95

# Enable MMR diversity re-ranking during evaluation
python eval/run_eval.py --use-mmr --mmr-lambda 0.70

# Benchmark live provider configured in .env (Ollama / Gemini / OpenAI)
python eval/run_eval.py --use-env
```

Results are saved to [`eval/latest_report.json`](eval/latest_report.json) and [`eval/latest_scorecard.md`](eval/latest_scorecard.md), and served live at `GET /v1/eval/latest`.

---

## Quickstart

### 1. Local Python (Linux / macOS / Windows — Offline Ready)

```bash
python -m venv .venv

# Activate virtual environment:
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# Install package + dev tools (editable install)
pip install -e ".[dev]"

# Copy sample config (Linux/macOS: cp .env.example .env | PowerShell: Copy-Item .env.example .env)
cp .env.example .env

# Run automated benchmark with CI quality gates
python eval/run_eval.py --min-mrr 0.90 --min-grounding 0.95

# Start FastAPI server + Dark-Mode Web UI
uvicorn hybrid_rag.api:app --reload --port 8000
```

Open:
- **RAG Workbench UI**: http://localhost:8000/
- **OpenAPI Swagger Docs**: http://localhost:8000/docs

### 2. Docker Compose

```bash
docker compose up --build
```

### 3. Switching to Ollama, Gemini, or OpenAI

Edit `.env` (no code changes needed):

```env
# Example: Local Ollama
RAG_LLM_PROVIDER=ollama
RAG_LLM_MODEL=qwen2.5:7b
RAG_OLLAMA_BASE_URL=http://localhost:11434

# Optional remote embeddings
RAG_EMBEDDING_PROVIDER=ollama
RAG_EMBEDDING_MODEL=nomic-embed-text
```

---

## API Examples

### Query (Hybrid Mode + MMR Diversity + Grounding Audit)

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Berapa batas waktu notifikasi kebocoran data pribadi menurut UU PDP?",
    "mode": "hybrid",
    "top_k": 5,
    "use_mmr": true,
    "mmr_lambda": 0.75
  }'
```

Returns `answer`, `citations`, `faithfulness_score`, `citation_precision`, `numeric_grounding_rate`, `violations`, `claim_audits`, and per-hit retrieval signal breakdowns.

### Query with Server-Sent Events (SSE) Streaming

```bash
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What PSI thresholds define amber and critical data drift?",
    "mode": "hybrid",
    "top_k": 5
  }'
```

Emits structured SSE events:
1. `event: metadata` — retrieved chunks with BM25/Dense/RRF/Rerank breakdown
2. `event: token` — incremental answer text deltas
3. `event: done` — final verified `QueryResponse` with citations, audit violations & `faithfulness_score`

### Ingest Markdown/Text (JSON) or Upload `.md`/`.txt`/`.pdf` (Multipart)

```bash
# JSON ingestion
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "payment_sla",
    "title": "Payment Gateway SLA",
    "content": "## Uptime\nPayment APIs maintain 99.99% uptime and p99 <= 120 ms.",
    "source_type": "markdown"
  }'

# File upload (.md, .txt, or .pdf)
curl -X POST http://localhost:8000/v1/ingest \
  -F "file=@path/to/policy.pdf" \
  -F "doc_id=policy_pdf"
```

---

## Project Structure

```text
hybrid-rag-eval/
├── data/corpus/               # 6 bilingual ID/EN enterprise Markdown knowledge documents
├── eval/
│   ├── qa_dataset.json        # 32 curated ID/EN queries (26 answerable + 6 unanswerable)
│   ├── run_eval.py            # Automated BM25 vs Dense vs Hybrid benchmark + CI quality gates
│   ├── latest_report.json     # Generated machine-readable JSON evaluation report
│   └── latest_scorecard.md    # Generated Markdown scorecard with 95% CIs
├── src/hybrid_rag/
│   ├── api.py                 # FastAPI REST endpoints + SSE streaming + Web UI mount
│   ├── chunking.py            # Structure-aware recursive Markdown/Text/PDF chunker
│   ├── config.py              # RAG_* environment variable settings
│   ├── engine.py              # HybridRAGEngine orchestrator
│   ├── grounding.py           # Strict citation & numeric grounding auditor + abstention gate
│   ├── providers.py           # Extractive-grounded, Ollama, Gemini & OpenAI async adapters
│   ├── retrieval.py           # Okapi BM25, Multi-View Vector, RRF, Cross-Signal Reranker & MMR
│   ├── schemas.py             # Pydantic v2 domain & API models
│   ├── store.py               # SQLite + NumPy/JSON persistent index store
│   ├── text_utils.py          # Bilingual ID/EN tokenizer, slang map & language detector
│   └── static/index.html      # Self-contained dark-mode RAG Workbench UI
├── tests/                     # Unit + FastAPI integration + eval CI gate tests (pytest)
├── CHANGELOG.md
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Development & Verification

```bash
ruff check src tests eval
pytest -v
python eval/run_eval.py --min-mrr 0.90 --min-grounding 0.95
```

---

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).


---

## Production Case Study

Hybrid retrieval (BM25 + multi-view dense vectors + RRF + cross-signal reranking), inline citation auditing, and automatic abstention patterns battle-tested in production inside an Indonesian live-commerce & digital marketing agency's AI Consultant toolkit:
- Grounds executive summaries, root-cause diagnostics, and follow-up Q&A across multi-brand sales, ads, live commerce, product, and creator records with Indonesian e-commerce synonym canonicalization and automated citation verification.
