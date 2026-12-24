"""Hybrid retrieval engine: Okapi BM25, Multi-View Dense Vector search, RRF, Cross-Signal Reranking, and MMR Diversity."""

from __future__ import annotations

import logging
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence

import httpx
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from hybrid_rag.config import Settings
from hybrid_rag.schemas import Chunk, RetrievalHit, RetrievalMode, RetrievalSignals
from hybrid_rag.text_utils import content_tokens, extract_bigrams, normalize_text, tokenize

logger = logging.getLogger(__name__)


class BM25Retriever:
    """Okapi BM25 retriever with bilingual ID/EN tokenization and structural field boost."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._doc_count: int = 0

    def fit(self, chunks: Sequence[Chunk]) -> None:
        """Build inverted document frequency and term frequency tables."""
        self.chunks = list(chunks)
        self._doc_count = len(self.chunks)
        self._doc_term_freqs = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            # Index exact + lightly stemmed tokens and lightly boost title/section tokens
            body_tokens = tokenize(chunk.text, remove_stopwords=True, apply_stem=False)
            body_stemmed = content_tokens(chunk.text)
            header_tokens = content_tokens(f"{chunk.title} {chunk.section}")

            tf: Counter[str] = Counter(body_tokens)
            # Add stemmed variants (without double-counting identical tokens)
            for tok in body_stemmed:
                if tok not in tf:
                    tf[tok] += 1
            for tok in header_tokens:
                tf[tok] += 1

            self._doc_term_freqs.append(tf)
            doc_len = sum(tf.values())
            self._doc_lengths.append(doc_len)
            for term in tf:
                df[term] += 1

        self._avgdl = (sum(self._doc_lengths) / self._doc_count) if self._doc_count else 1.0
        # Lucene-style positive BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
        self._idf = {
            term: math.log(1.0 + (self._doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def term_idf(self, term: str) -> float:
        """Return BM25 IDF weight for a term (defaults to high weight for OOV terms)."""
        if term in self._idf:
            return self._idf[term]
        return math.log(1.0 + (self._doc_count + 0.5) / 0.5) if self._doc_count else 1.0

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float, list[str]]]:
        """Return [(chunk_idx, bm25_score, matched_terms)] sorted descending."""
        if not self.chunks:
            return []

        raw_q = tokenize(query, remove_stopwords=True, apply_stem=False)
        stemmed_q = content_tokens(query)
        query_terms = list(dict.fromkeys(raw_q + stemmed_q))
        if not query_terms:
            return []

        scored: list[tuple[int, float, list[str]]] = []
        for idx, tf in enumerate(self._doc_term_freqs):
            dl = self._doc_lengths[idx]
            norm_factor = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-6)))
            score = 0.0
            matched: list[str] = []
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + norm_factor))
                matched.append(term)
            if score > 0.0:
                scored.append((idx, score, matched))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class EmbeddingBackend(ABC):
    """Pluggable interface for offline and remote dense embedding providers."""

    name: str = "base"

    @abstractmethod
    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """Fit (if applicable) and return L2-normalized float32 embeddings of shape (N, D)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into an L2-normalized float32 vector of shape (D,)."""


class LocalSVDEmbeddingBackend(EmbeddingBackend):
    """Offline dense semantic embedder using word + char_wb TF-IDF + TruncatedSVD (LSA)."""

    def __init__(self, n_components: int = 128, random_state: int = 42) -> None:
        self.name = f"local-svd-{n_components}"
        self.n_components = n_components
        self.random_state = random_state
        self._word_vec = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9._/-]*\b",
            max_features=8000,
        )
        self._char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            sublinear_tf=True,
            ngram_range=(3, 5),
            max_features=12000,
        )
        self._svd: TruncatedSVD | None = None
        self._has_word_vocab = False
        self._has_char_vocab = False
        self._fitted = False

    def _vectorize(self, texts: Sequence[str], *, fit: bool) -> csr_matrix:
        cleaned = [normalize_text(t) for t in texts]
        mats: list[csr_matrix] = []

        if fit:
            try:
                w_mat = self._word_vec.fit_transform(cleaned)
                self._has_word_vocab = w_mat.shape[1] > 0
                if self._has_word_vocab:
                    mats.append((w_mat * 1.15).tocsr())
            except ValueError:
                self._has_word_vocab = False

            try:
                c_mat = self._char_vec.fit_transform(cleaned)
                self._has_char_vocab = c_mat.shape[1] > 0
                if self._has_char_vocab:
                    mats.append((c_mat * 0.85).tocsr())
            except ValueError:
                self._has_char_vocab = False
        else:
            if self._has_word_vocab:
                mats.append((self._word_vec.transform(cleaned) * 1.15).tocsr())
            if self._has_char_vocab:
                mats.append((self._char_vec.transform(cleaned) * 0.85).tocsr())

        if not mats:
            return csr_matrix((len(cleaned), 1), dtype=np.float32)
        if len(mats) == 1:
            return mats[0]
        # Weight word features slightly higher while retaining subword char_wb morphology
        return hstack(mats).tocsr()

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            self._fitted = False
            self._svd = None
            return np.zeros((0, 1), dtype=np.float32)

        sparse_mat = self._vectorize(texts, fit=True)
        n_samples, n_features = sparse_mat.shape
        max_rank = min(self.n_components, n_samples - 1, n_features - 1)

        if max_rank >= 2:
            self._svd = TruncatedSVD(n_components=max_rank, random_state=self.random_state)
            dense = self._svd.fit_transform(sparse_mat)
        else:
            self._svd = None
            dense = sparse_mat.toarray()

        dense_norm = normalize(dense, norm="l2", axis=1).astype(np.float32)
        self._fitted = True
        return dense_norm

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            return np.zeros((1,), dtype=np.float32)
        sparse_q = self._vectorize([query], fit=False)
        dense_q = self._svd.transform(sparse_q) if self._svd is not None else sparse_q.toarray()
        return normalize(dense_q, norm="l2", axis=1)[0].astype(np.float32)


class OllamaEmbeddingBackend(EmbeddingBackend):
    """Remote dense embeddings via Ollama `/api/embeddings`."""

    def __init__(self, base_url: str, model: str, timeout: float = 30.0) -> None:
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _fetch(self, text: str, *, client: httpx.Client | None = None) -> np.ndarray:
        if client is not None:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
            )
        else:
            resp = httpx.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout,
            )
        resp.raise_for_status()
        vec = np.asarray(resp.json()["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        with httpx.Client(timeout=self.timeout) as client:
            return np.vstack([self._fetch(t, client=client) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._fetch(query)


class GeminiEmbeddingBackend(EmbeddingBackend):
    """Remote dense embeddings via Google Gemini `embedContent` REST API (header auth)."""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 30.0) -> None:
        self.name = f"gemini:{model}"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _fetch(self, text: str, *, client: httpx.Client | None = None) -> np.ndarray:
        url = f"{self.base_url}/models/{self.model}:embedContent"
        payload = {"content": {"parts": [{"text": text}]}}
        if client is not None:
            resp = client.post(url, headers=self._headers(), json=payload)
        else:
            resp = httpx.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        vec = np.asarray(resp.json()["embedding"]["values"], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        with httpx.Client(timeout=self.timeout) as client:
            return np.vstack([self._fetch(t, client=client) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._fetch(query)


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Remote dense embeddings via OpenAI `/v1/embeddings` REST API."""

    _BATCH_SIZE = 128

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 30.0) -> None:
        self.name = f"openai:{model}"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _fetch_batch(
        self,
        texts: Sequence[str],
        *,
        client: httpx.Client | None = None,
    ) -> np.ndarray:
        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "input": list(texts)}
        if client is not None:
            resp = client.post(url, headers=headers, json=payload)
        else:
            resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        mat = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        return normalize(mat, norm="l2", axis=1).astype(np.float32)

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        batches: list[np.ndarray] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self._BATCH_SIZE):
                batches.append(
                    self._fetch_batch(texts[start : start + self._BATCH_SIZE], client=client)
                )
        return np.vstack(batches).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._fetch_batch([query])[0]


def create_embedding_backend(settings: Settings) -> EmbeddingBackend:
    """Instantiate configured embedding backend, falling back safely to local SVD."""
    provider = settings.embedding_provider
    if provider == "ollama":
        return OllamaEmbeddingBackend(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
            timeout=settings.llm_timeout_seconds,
        )
    if provider == "gemini":
        if settings.gemini_api_key:
            return GeminiEmbeddingBackend(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
                model=settings.embedding_model,
                timeout=settings.llm_timeout_seconds,
            )
        logger.warning(
            "RAG_EMBEDDING_PROVIDER=gemini set without RAG_GEMINI_API_KEY; falling back to local-svd."
        )
    if provider == "openai":
        if settings.openai_api_key:
            return OpenAIEmbeddingBackend(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model=settings.embedding_model,
                timeout=settings.llm_timeout_seconds,
            )
        logger.warning(
            "RAG_EMBEDDING_PROVIDER=openai set without RAG_OPENAI_API_KEY; falling back to local-svd."
        )
    return LocalSVDEmbeddingBackend(n_components=settings.embedding_dim)


class DenseVectorRetriever:
    """L2-normalized dense vector retriever with cosine similarity search."""

    def __init__(self, backend: EmbeddingBackend | None = None) -> None:
        self.backend = backend or LocalSVDEmbeddingBackend()
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    @staticmethod
    def _chunk_repr(chunk: Chunk) -> str:
        return f"{chunk.title}\n{chunk.section}\n{chunk.text}"

    def fit(self, chunks: Sequence[Chunk]) -> np.ndarray:
        """Compute L2-normalized embeddings for all chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.embeddings = np.zeros((0, 1), dtype=np.float32)
            return self.embeddings
        texts = [self._chunk_repr(c) for c in self.chunks]
        self.embeddings = self.backend.fit_transform(texts)
        return self.embeddings

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return [(chunk_idx, cosine_similarity)] sorted descending."""
        if not self.chunks or self.embeddings.shape[0] == 0:
            return []
        q_vec = self.backend.embed_query(query)
        if q_vec.shape[0] != self.embeddings.shape[1]:
            return []
        sims = self.embeddings @ q_vec
        # Clip to [0, 1] since negative cosine angles indicate orthogonal/unrelated topics
        sims = np.clip(sims, 0.0, 1.0)
        top_indices = np.argsort(-sims, kind="stable")[:top_k]
        return [(int(idx), float(sims[idx])) for idx in top_indices]

    def score_all(self, query: str) -> np.ndarray:
        """Compute clipped cosine similarity for every chunk."""
        if not self.chunks or self.embeddings.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        q_vec = self.backend.embed_query(query)
        if q_vec.shape[0] != self.embeddings.shape[1]:
            return np.zeros((len(self.chunks),), dtype=np.float32)
        return np.clip(self.embeddings @ q_vec, 0.0, 1.0)


_ENTITY_TOKEN_RE = re.compile(
    r"(?:\b[A-Z]{2,}[A-Z0-9_-]*\b|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b|"
    r"(?:Rp|USD|IDR|EUR|\$|€|£)\s*\d[\d.,]*\w*|\b\d+(?:[.,:/-]\d+)*(?:%|x|ms|s|m|h|jam|hari)?\b)"
)


def _extract_entity_view_text(chunk: Chunk) -> str:
    """Extract numbers, codes, acronyms, and capitalized entities for the entity view."""
    combined = f"{chunk.title} {chunk.section} {chunk.text}"
    matches = _ENTITY_TOKEN_RE.findall(combined)
    if matches:
        return " ".join(matches)
    return f"{chunk.title} {chunk.section}"


class MultiViewVectorRetriever:
    """L2-normalized Multi-View dense retriever fusing body, header, and entity semantic views.

    The primary body view uses the configured `EmbeddingBackend` (local SVD or remote API),
    while auxiliary structural (header) and entity/numeric views use fast local SVD so remote
    embedding providers are only invoked once per query.
    """

    def __init__(
        self,
        backend: EmbeddingBackend | None = None,
        *,
        enable_multi_view: bool = True,
        view_weights: dict[str, float] | None = None,
        aux_dim: int = 64,
    ) -> None:
        self.backend = backend or LocalSVDEmbeddingBackend()
        self.enable_multi_view = enable_multi_view
        weights = view_weights or {"body": 0.72, "header": 0.18, "entity": 0.10}
        total_w = sum(max(0.0, float(v)) for v in weights.values()) or 1.0
        self.view_weights: dict[str, float] = {
            k: max(0.0, float(v)) / total_w for k, v in weights.items()
        }
        self._header_backend = LocalSVDEmbeddingBackend(n_components=aux_dim, random_state=43)
        self._entity_backend = LocalSVDEmbeddingBackend(n_components=aux_dim, random_state=44)
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.view_embeddings: dict[str, np.ndarray] = {}

    @staticmethod
    def _body_repr(chunk: Chunk) -> str:
        return f"{chunk.title}\n{chunk.section}\n{chunk.text}"

    @staticmethod
    def _header_repr(chunk: Chunk) -> str:
        return f"{chunk.title} {chunk.section}".strip()

    def fit(self, chunks: Sequence[Chunk]) -> np.ndarray:
        """Compute L2-normalized embeddings across all configured semantic views."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.embeddings = np.zeros((0, 1), dtype=np.float32)
            self.view_embeddings = {}
            return self.embeddings

        body_texts = [self._body_repr(c) for c in self.chunks]
        body_vecs = self.backend.fit_transform(body_texts)
        self.embeddings = body_vecs
        self.view_embeddings = {"body": body_vecs}

        if self.enable_multi_view:
            header_texts = [self._header_repr(c) for c in self.chunks]
            entity_texts = [_extract_entity_view_text(c) for c in self.chunks]
            self.view_embeddings["header"] = self._header_backend.fit_transform(header_texts)
            self.view_embeddings["entity"] = self._entity_backend.fit_transform(entity_texts)

        return self.embeddings

    def score_views(self, query: str) -> dict[str, np.ndarray]:
        """Return per-view clipped cosine similarity arrays for every chunk."""
        n = len(self.chunks)
        if n == 0 or self.embeddings.shape[0] == 0:
            return {}

        scores: dict[str, np.ndarray] = {}
        body_q = self.backend.embed_query(query)
        if body_q.shape[0] == self.embeddings.shape[1]:
            scores["body"] = np.clip(self.embeddings @ body_q, 0.0, 1.0)
        else:
            scores["body"] = np.zeros((n,), dtype=np.float32)

        if self.enable_multi_view and "header" in self.view_embeddings:
            h_mat = self.view_embeddings["header"]
            h_q = self._header_backend.embed_query(query)
            scores["header"] = (
                np.clip(h_mat @ h_q, 0.0, 1.0)
                if h_q.shape[0] == h_mat.shape[1]
                else np.zeros((n,), dtype=np.float32)
            )
            e_mat = self.view_embeddings["entity"]
            e_q = self._entity_backend.embed_query(query)
            scores["entity"] = (
                np.clip(e_mat @ e_q, 0.0, 1.0)
                if e_q.shape[0] == e_mat.shape[1]
                else np.zeros((n,), dtype=np.float32)
            )

        return scores

    def score_all(self, query: str) -> np.ndarray:
        """Compute weighted multi-view cosine similarity for every chunk."""
        if not self.chunks or self.embeddings.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        view_scores = self.score_views(query)
        if not self.enable_multi_view or len(view_scores) == 1:
            return view_scores.get("body", np.zeros((len(self.chunks),), dtype=np.float32))

        combined = np.zeros((len(self.chunks),), dtype=np.float32)
        used_weight = 0.0
        for view_name, vec in view_scores.items():
            w = self.view_weights.get(view_name, 0.0)
            if w > 0.0:
                combined += w * vec
                used_weight += w
        if used_weight > 0.0:
            combined /= used_weight
        return np.clip(combined, 0.0, 1.0)

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return [(chunk_idx, fused_cosine_similarity)] sorted descending."""
        sims = self.score_all(query)
        if sims.size == 0:
            return []
        top_indices = np.argsort(-sims, kind="stable")[:top_k]
        return [(int(idx), float(sims[idx])) for idx in top_indices]


class MMRDiversityReranker:
    """Maximal Marginal Relevance (MMR) deduplication & diversity re-ranker.

    Selects items iteratively maximizing:
        MMR(i) = lambda_mult * Rel(i, q) - (1 - lambda_mult) * max_{j in Selected} Sim(i, j)
    """

    def __init__(self, lambda_mult: float = 0.75) -> None:
        self.lambda_mult = max(0.0, min(1.0, float(lambda_mult)))

    @staticmethod
    def _pairwise_similarity(
        idx_a: int,
        idx_b: int,
        embeddings: np.ndarray | None,
        token_sets: dict[int, set[str]],
    ) -> float:
        vec_sim = 0.0
        if (
            embeddings is not None
            and embeddings.ndim == 2
            and idx_a < embeddings.shape[0]
            and idx_b < embeddings.shape[0]
        ):
            vec_sim = float(np.clip(np.dot(embeddings[idx_a], embeddings[idx_b]), 0.0, 1.0))

        tok_a = token_sets.get(idx_a, set())
        tok_b = token_sets.get(idx_b, set())
        jaccard = (len(tok_a & tok_b) / len(tok_a | tok_b)) if (tok_a or tok_b) else 0.0
        return max(vec_sim, jaccard)

    def rerank(
        self,
        candidates: Sequence[tuple[int, RetrievalHit]],
        *,
        embeddings: np.ndarray | None = None,
        top_k: int = 5,
        lambda_mult: float | None = None,
    ) -> list[RetrievalHit]:
        """Apply MMR selection over candidate (chunk_idx, RetrievalHit) pairs."""
        if not candidates or top_k <= 0:
            return []

        lam = self.lambda_mult if lambda_mult is None else max(0.0, min(1.0, float(lambda_mult)))
        if lam >= 1.0 or len(candidates) <= 1:
            selected = [hit for _, hit in candidates[:top_k]]
            for rank, hit in enumerate(selected, start=1):
                hit.rank = rank
            return selected

        scores = [float(hit.score) for _, hit in candidates]
        max_score = max(scores) if scores else 1.0
        min_score = min(scores) if scores else 0.0
        span = max_score - min_score

        rel_map: dict[int, float] = {}
        token_sets: dict[int, set[str]] = {}
        for chunk_idx, hit in candidates:
            rel_map[chunk_idx] = (
                (float(hit.score) - min_score) / span if span > 1e-9 else 1.0
            )
            token_sets[chunk_idx] = set(content_tokens(hit.chunk.text))

        remaining = list(candidates)
        selected_indices: list[int] = []
        selected_hits: list[RetrievalHit] = []

        # Always start with the highest-relevance candidate
        first_idx, first_hit = remaining.pop(0)
        selected_indices.append(first_idx)
        selected_hits.append(first_hit)

        while remaining and len(selected_hits) < top_k:
            best_pos = 0
            best_mmr = -float("inf")
            for pos, (cand_idx, _cand_hit) in enumerate(remaining):
                rel = rel_map[cand_idx]
                max_redundancy = max(
                    self._pairwise_similarity(cand_idx, sel_idx, embeddings, token_sets)
                    for sel_idx in selected_indices
                )
                mmr_score = lam * rel - (1.0 - lam) * max_redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos

            chosen_idx, chosen_hit = remaining.pop(best_pos)
            selected_indices.append(chosen_idx)
            selected_hits.append(chosen_hit)

        for rank, hit in enumerate(selected_hits, start=1):
            hit.rank = rank
        return selected_hits


class ReciprocalRankFusion:
    """Rank-based fusion combining BM25 and Dense ranked lists via 1 / (k + rank)."""

    def __init__(self, k: int = 60, bm25_weight: float = 1.0, dense_weight: float = 1.0) -> None:
        self.k = k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def fuse(
        self,
        bm25_ranked: Sequence[tuple[int, float, list[str]]],
        dense_ranked: Sequence[tuple[int, float]],
    ) -> list[dict[str, object]]:
        """Merge ranked lists while preserving per-retriever ranks and raw scores."""
        merged: dict[int, dict[str, object]] = {}

        for rank, (idx, score, matched) in enumerate(bm25_ranked, start=1):
            entry = merged.setdefault(
                idx,
                {
                    "idx": idx,
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                    "dense_rank": None,
                    "dense_score": 0.0,
                    "rrf_score": 0.0,
                    "matched_terms": [],
                },
            )
            entry["bm25_rank"] = rank
            entry["bm25_score"] = float(score)
            entry["matched_terms"] = list(matched)
            entry["rrf_score"] = float(entry["rrf_score"]) + self.bm25_weight / (self.k + rank)

        for rank, (idx, score) in enumerate(dense_ranked, start=1):
            entry = merged.setdefault(
                idx,
                {
                    "idx": idx,
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                    "dense_rank": None,
                    "dense_score": 0.0,
                    "rrf_score": 0.0,
                    "matched_terms": [],
                },
            )
            entry["dense_rank"] = rank
            entry["dense_score"] = float(score)
            entry["rrf_score"] = float(entry["rrf_score"]) + self.dense_weight / (self.k + rank)

        results = list(merged.values())
        results.sort(
            key=lambda item: (float(item["rrf_score"]), float(item["dense_score"]), float(item["bm25_score"])),
            reverse=True,
        )
        return results

    def fuse_many(
        self,
        ranked_lists: Sequence[Sequence[tuple[int, float]]],
        weights: Sequence[float] | None = None,
    ) -> list[tuple[int, float]]:
        """General N-way Reciprocal Rank Fusion over arbitrary ranked lists of (idx, score)."""
        if not ranked_lists:
            return []
        list_weights = (
            list(weights) if weights is not None else [1.0] * len(ranked_lists)
        )
        if len(list_weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length")

        scores: dict[int, float] = {}
        for ranked, weight in zip(ranked_lists, list_weights, strict=True):
            for rank, (idx, _raw_score) in enumerate(ranked, start=1):
                scores[idx] = scores.get(idx, 0.0) + float(weight) / (self.k + rank)

        return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class CrossSignalReranker:
    """Second-stage reranker combining RRF, IDF term coverage, phrases, headers, and proximity."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self._max_rrf = 2.0 / (rrf_k + 1.0)

    def compute_signals(
        self,
        *,
        query: str,
        chunk: Chunk,
        rrf_score: float,
        dense_score: float,
        bm25_retriever: BM25Retriever,
    ) -> tuple[float, RetrievalSignals, list[str]]:
        """Compute bounded [0, 1] composite rerank score and explainable signal breakdown."""
        q_tokens = content_tokens(query)
        unique_q = list(dict.fromkeys(q_tokens))
        chunk_tokens = content_tokens(chunk.text)
        header_tokens = content_tokens(f"{chunk.title} {chunk.section}")
        combined_tokens = header_tokens + chunk_tokens
        combined_set = set(combined_tokens)
        header_set = set(header_tokens)

        # 1. Normalized RRF consensus score
        rrf_norm = min(1.0, rrf_score / self._max_rrf) if self._max_rrf > 0 else 0.0

        # 2. IDF-weighted query term coverage
        if unique_q:
            total_idf = sum(bm25_retriever.term_idf(t) for t in unique_q)
            matched_terms = [t for t in unique_q if t in combined_set]
            matched_idf = sum(bm25_retriever.term_idf(t) for t in matched_terms)
            term_coverage = matched_idf / max(total_idf, 1e-6)
        else:
            matched_terms = []
            term_coverage = 0.0

        # 3. Exact phrase & bigram match boost
        norm_q = normalize_text(query).lower().strip()
        norm_full = normalize_text(f"{chunk.title} {chunk.section} {chunk.text}").lower()
        q_bigrams = extract_bigrams(q_tokens)
        c_bigrams = extract_bigrams(combined_tokens)
        bigram_overlap = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
        exact_substring = 1.0 if (len(norm_q) >= 8 and norm_q in norm_full) else 0.0
        phrase_boost = min(1.0, 0.7 * bigram_overlap + 0.3 * exact_substring)

        # 4. Title & section heading alignment
        if unique_q:
            header_idf = sum(bm25_retriever.term_idf(t) for t in unique_q if t in header_set)
            total_idf = sum(bm25_retriever.term_idf(t) for t in unique_q)
            title_section_match = min(1.0, header_idf / max(total_idf, 1e-6))
        else:
            title_section_match = 0.0

        # 5. Term proximity: tighter span between distinct matched query terms in chunk
        proximity = self._compute_proximity(matched_terms, chunk_tokens)

        # 6. Dense cosine similarity
        dense_sim = max(0.0, min(1.0, float(dense_score)))

        # Weighted linear combination bounded to [0, 1]
        rerank_score = (
            0.32 * rrf_norm
            + 0.25 * term_coverage
            + 0.18 * dense_sim
            + 0.10 * phrase_boost
            + 0.08 * title_section_match
            + 0.07 * proximity
        )
        rerank_score = round(max(0.0, min(1.0, rerank_score)), 4)

        signals = RetrievalSignals(
            rrf_norm=round(rrf_norm, 4),
            term_coverage=round(term_coverage, 4),
            phrase_boost=round(phrase_boost, 4),
            title_section_match=round(title_section_match, 4),
            proximity=round(proximity, 4),
            dense_sim=round(dense_sim, 4),
        )
        return rerank_score, signals, matched_terms

    @staticmethod
    def _compute_proximity(matched_terms: Sequence[str], chunk_tokens: Sequence[str]) -> float:
        """Score how tightly matched query terms cluster within the chunk text."""
        if len(matched_terms) <= 1:
            return 0.5 if len(matched_terms) == 1 else 0.0

        positions: dict[str, list[int]] = {}
        target_set = set(matched_terms)
        for pos, tok in enumerate(chunk_tokens):
            if tok in target_set:
                positions.setdefault(tok, []).append(pos)

        present_terms = list(positions.keys())
        if len(present_terms) <= 1:
            return 0.35 if present_terms else 0.0

        # Sliding window minimum span covering all present matched terms
        merged_pos = sorted(
            (pos, term) for term, pos_list in positions.items() for pos in pos_list
        )
        counts: Counter[str] = Counter()
        needed = len(present_terms)
        have = 0
        left = 0
        best_span = len(chunk_tokens) + 1

        for right, (r_pos, r_term) in enumerate(merged_pos):
            counts[r_term] += 1
            if counts[r_term] == 1:
                have += 1
            while have == needed and left <= right:
                l_pos, l_term = merged_pos[left]
                span = r_pos - l_pos + 1
                if span < best_span:
                    best_span = span
                counts[l_term] -= 1
                if counts[l_term] == 0:
                    have -= 1
                left += 1

        if best_span > len(chunk_tokens):
            return 0.0
        # Ideal tight span == needed -> 1.0; decays smoothly as distance widens
        excess = max(0, best_span - needed)
        return float(1.0 / (1.0 + excess / 12.0))


class HybridRetriever:
    """Unified retriever supporting 'bm25', 'dense', and 'hybrid' (RRF + Rerank + optional MMR) modes."""

    def __init__(
        self,
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        candidate_pool_size: int = 25,
        embedding_backend: EmbeddingBackend | None = None,
        enable_multi_view: bool = True,
        mmr_lambda: float = 0.75,
    ) -> None:
        self.bm25 = BM25Retriever(k1=bm25_k1, b=bm25_b)
        self.dense = MultiViewVectorRetriever(
            backend=embedding_backend,
            enable_multi_view=enable_multi_view,
        )
        self.rrf = ReciprocalRankFusion(k=rrf_k)
        self.reranker = CrossSignalReranker(rrf_k=rrf_k)
        self.mmr = MMRDiversityReranker(lambda_mult=mmr_lambda)
        self.candidate_pool_size = candidate_pool_size
        self.chunks: list[Chunk] = []

    def index(self, chunks: Sequence[Chunk]) -> np.ndarray:
        """Fit both BM25 and Multi-View Dense indices over all chunks."""
        self.chunks = list(chunks)
        self.bm25.fit(self.chunks)
        return self.dense.fit(self.chunks)

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        use_mmr: bool = False,
        mmr_lambda: float | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve and score top-k chunks in bm25, dense, or hybrid mode (with optional MMR)."""
        if not self.chunks:
            return []

        pool = max(self.candidate_pool_size, top_k * 3)
        bm25_ranked = self.bm25.search(query, top_k=pool)
        all_dense_scores = self.dense.score_all(query)
        if all_dense_scores.size > 0:
            top_dense_idx = np.argsort(-all_dense_scores, kind="stable")[:pool]
            dense_ranked = [(int(idx), float(all_dense_scores[idx])) for idx in top_dense_idx]
        else:
            dense_ranked = []

        bm25_map: dict[int, tuple[int, float, list[str]]] = {
            idx: (rank, score, matched)
            for rank, (idx, score, matched) in enumerate(bm25_ranked, start=1)
        }
        dense_map: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(dense_ranked, start=1)
        }

        if mode == "bm25":
            limit = pool if use_mmr else top_k
            bm25_candidates: list[tuple[int, RetrievalHit]] = []
            for rank, (idx, b_score, matched) in enumerate(bm25_ranked[:limit], start=1):
                chunk = self.chunks[idx]
                d_rank, d_score = dense_map.get(idx, (None, float(all_dense_scores[idx])))
                rrf_val = 1.0 / (self.rrf.k + rank)
                rerank_score, signals, sig_terms = self.reranker.compute_signals(
                    query=query,
                    chunk=chunk,
                    rrf_score=rrf_val,
                    dense_score=d_score,
                    bm25_retriever=self.bm25,
                )
                bm25_candidates.append(
                    (
                        idx,
                        RetrievalHit(
                            chunk=chunk,
                            rank=rank,
                            score=round(b_score, 4),
                            bm25_rank=rank,
                            bm25_score=round(b_score, 4),
                            dense_rank=d_rank,
                            dense_score=round(d_score, 4),
                            rrf_score=round(rrf_val, 5),
                            rerank_score=rerank_score,
                            matched_terms=sorted(set(matched) | set(sig_terms)),
                            signals=signals,
                        ),
                    )
                )
            if use_mmr:
                return self.mmr.rerank(
                    bm25_candidates,
                    embeddings=self.dense.embeddings,
                    top_k=top_k,
                    lambda_mult=mmr_lambda,
                )
            return [hit for _, hit in bm25_candidates[:top_k]]

        if mode == "dense":
            limit = pool if use_mmr else top_k
            dense_candidates: list[tuple[int, RetrievalHit]] = []
            for rank, (idx, d_score) in enumerate(dense_ranked[:limit], start=1):
                chunk = self.chunks[idx]
                b_entry = bm25_map.get(idx)
                b_rank = b_entry[0] if b_entry else None
                b_score = b_entry[1] if b_entry else 0.0
                matched = b_entry[2] if b_entry else []
                rrf_val = 1.0 / (self.rrf.k + rank)
                rerank_score, signals, sig_terms = self.reranker.compute_signals(
                    query=query,
                    chunk=chunk,
                    rrf_score=rrf_val,
                    dense_score=d_score,
                    bm25_retriever=self.bm25,
                )
                dense_candidates.append(
                    (
                        idx,
                        RetrievalHit(
                            chunk=chunk,
                            rank=rank,
                            score=round(d_score, 4),
                            bm25_rank=b_rank,
                            bm25_score=round(b_score, 4),
                            dense_rank=rank,
                            dense_score=round(d_score, 4),
                            rrf_score=round(rrf_val, 5),
                            rerank_score=rerank_score,
                            matched_terms=sorted(set(matched) | set(sig_terms)),
                            signals=signals,
                        ),
                    )
                )
            if use_mmr:
                return self.mmr.rerank(
                    dense_candidates,
                    embeddings=self.dense.embeddings,
                    top_k=top_k,
                    lambda_mult=mmr_lambda,
                )
            return [hit for _, hit in dense_candidates[:top_k]]

        # Hybrid mode: RRF fusion + Cross-Signal Reranking (+ optional MMR diversity)
        fused = self.rrf.fuse(bm25_ranked, dense_ranked)[:pool]
        scored_candidates: list[tuple[int, RetrievalHit]] = []
        for item in fused:
            idx = int(item["idx"])  # type: ignore[arg-type]
            chunk = self.chunks[idx]
            d_score = float(item["dense_score"])  # type: ignore[arg-type]
            if d_score == 0.0 and idx < len(all_dense_scores):
                d_score = float(all_dense_scores[idx])
            rrf_val = float(item["rrf_score"])  # type: ignore[arg-type]
            rerank_score, signals, sig_terms = self.reranker.compute_signals(
                query=query,
                chunk=chunk,
                rrf_score=rrf_val,
                dense_score=d_score,
                bm25_retriever=self.bm25,
            )
            matched_bm25 = list(item["matched_terms"])  # type: ignore[arg-type]
            scored_candidates.append(
                (
                    idx,
                    RetrievalHit(
                        chunk=chunk,
                        rank=0,
                        score=rerank_score,
                        bm25_rank=item["bm25_rank"],  # type: ignore[arg-type]
                        bm25_score=round(float(item["bm25_score"]), 4),  # type: ignore[arg-type]
                        dense_rank=item["dense_rank"],  # type: ignore[arg-type]
                        dense_score=round(d_score, 4),
                        rrf_score=round(rrf_val, 5),
                        rerank_score=rerank_score,
                        matched_terms=sorted(set(matched_bm25) | set(sig_terms)),
                        signals=signals,
                    ),
                )
            )

        scored_candidates.sort(
            key=lambda pair: (pair[1].rerank_score, pair[1].rrf_score, pair[1].dense_score),
            reverse=True,
        )
        if use_mmr:
            return self.mmr.rerank(
                scored_candidates,
                embeddings=self.dense.embeddings,
                top_k=top_k,
                lambda_mult=mmr_lambda,
            )

        top_hits = [hit for _, hit in scored_candidates[:top_k]]
        for rank, hit in enumerate(top_hits, start=1):
            hit.rank = rank
        return top_hits
