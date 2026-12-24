### Hybrid RAG Eval Scorecard (32 queries: 26 answerable, 6 unanswerable | 6 docs, 55 chunks)

#### Retrieval Metrics (95% CI: Wilson for Proportions, Bootstrap for Graded Ranks)

| Mode | Recall@3 | Recall@5 (95% CI) | Precision@5 | MRR@5 (95% CI) | NDCG@5 (95% CI) | Latency p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | 100.0% | 100.0% [87.1–100.0%] | 83.1% | 1.000 [1.000–1.000] | 0.870 [0.805–0.928] | 180.95 / 317.77 |
| DENSE | 100.0% | 100.0% [87.1–100.0%] | 83.9% | 1.000 [1.000–1.000] | 0.875 [0.801–0.942] | 157.50 / 295.06 |
| **HYBRID (RRF+Rerank)** | 100.0% | 100.0% [87.1–100.0%] | 85.4% | 1.000 [1.000–1.000] | 0.890 [0.836–0.938] | 257.87 / 513.75 |

#### Faithfulness, Numeric Grounding & Abstention

| Mode | Citation Precision (95% CI) | Numeric Grounding (95% CI) | Faithfulness | Keyword Recall | Abstention Acc (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 | 100.0% [96.3–100.0%] | 100.0% [95.5–100.0%] | 100.0% | 80.1% | 96.9% [84.3–99.5%] |
| DENSE | 100.0% [96.3–100.0%] | 100.0% [95.4–100.0%] | 100.0% | 82.0% | 96.9% [84.3–99.5%] |
| **HYBRID (RRF+Rerank)** | 100.0% [96.3–100.0%] | 100.0% [95.7–100.0%] | 100.0% | 82.0% | 96.9% [84.3–99.5%] |

#### CI Quality Gate Results

| Mode | Metric | Actual | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| hybrid | `mrr` | 1.0000 | >= 0.9000 | **PASS** |
| hybrid | `numeric_grounding_rate` | 1.0000 | >= 0.9500 | **PASS** |
