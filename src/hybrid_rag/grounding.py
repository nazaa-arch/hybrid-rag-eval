"""Strict citation grounding, numeric hallucination auditing, and automatic abstention."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from hybrid_rag.schemas import (
    AuditFlagType,
    Citation,
    ClaimAudit,
    GroundingViolation,
    RetrievalHit,
)
from hybrid_rag.text_utils import (
    char_ngrams,
    content_tokens,
    extract_bigrams,
    normalize_text,
    split_sentences,
)

# Matches both [doc_id#chunk_id] and [doc_id] while ignoring markdown links [text](url)
_CITATION_TAG_RE = re.compile(r"\[([a-zA-Z0-9_.-]+(?:#[a-zA-Z0-9_.-]+)?)\](?!\()")
_NUMERIC_QUERY_RE = re.compile(
    r"\b(berapa|batas|maksimal|minimal|lama|durasi|persen|denda|sanksi|jam|hari|tahun|"
    r"threshold|thresholds|sla|slo|latency|p50|p95|p99|how many|how long|what is the|"
    r"percentage|ratio|budget|roas|cost|revenue|price)\b",
    re.IGNORECASE,
)
_HAS_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?%?")

# Ordered patterns for structured numeric figure extraction
_NUMERIC_FIGURE_RE = re.compile(
    r"(?P<date>\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b)"
    r"|(?P<currency>(?:(?:Rp\.?|IDR|USD|EUR|SGD|GBP)\s*|[$€£])\d[\d.,]*(?:\s*(?:k|m|b|t|rb|ribu|jt|juta|miliar|triliun)\b)?)"
    r"|(?P<percent>(?<![a-zA-Z0-9_.-])\d+(?:[.,]\d+)?(?:\s*(?:%|persen\b|percent\b)))"
    r"|(?P<multiplier>(?<![a-zA-Z0-9_.-])\d+(?:[.,]\d+)?x(?:\d+)?(?![a-zA-Z0-9_]))"
    r"|(?P<number>(?<![a-zA-Z0-9_.-])\d+(?:[.,]\d+)*(?![a-zA-Z0-9_.-]))",
    re.IGNORECASE,
)

_SCALE_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "rb": 1e3,
    "ribu": 1e3,
    "m": 1e6,
    "jt": 1e6,
    "juta": 1e6,
    "b": 1e9,
    "miliar": 1e9,
    "t": 1e12,
    "triliun": 1e12,
}


@dataclass(frozen=True)
class ExtractedNumber:
    """Normalized numeric figure extracted from a claim or source chunk."""

    raw: str
    kind: Literal["date", "currency", "percent", "multiplier", "number"]
    canonical_keys: frozenset[str]


def _parse_numeric_magnitude(num_str: str) -> float | None:
    """Parse US or ID/EU formatted numbers into a float."""
    s = num_str.strip()
    if not s:
        return None
    # Multiple dots like 10.000.000 -> thousands separator
    if s.count(".") > 1 and "," not in s:
        s = s.replace(".", "")
    # Multiple commas like 1,000,000 -> thousands separator
    elif s.count(",") > 1 and "." not in s:
        s = s.replace(",", "")
    # Both comma and dot present -> whichever appears last is decimal separator
    elif "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    # Single comma: if exactly 3 trailing digits (e.g. 1,200), treat as thousands; else decimal
    elif "," in s:
        left, right = s.split(",", 1)
        s = f"{left}{right}" if (len(right) == 3 and left.isdigit()) else f"{left}.{right}"
    # Single dot: if exactly 3 trailing digits and >=1 digit before and >0 (e.g. 10.000 in Rp 10.000),
    # caller may compare both float and thousands-stripped forms; handle default decimal here.
    try:
        return float(s)
    except ValueError:
        return None


def _fmt_float(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_numeric_figures(text: str) -> list[ExtractedNumber]:
    """Extract normalized numeric figures (currencies, percentages, ROAS/multipliers, dates, numbers)."""
    cleaned = normalize_text(text)
    # Remove bracketed citation tags before extracting numbers so [doc1#c002] never leaks digits
    cleaned = _CITATION_TAG_RE.sub(" ", cleaned)
    results: list[ExtractedNumber] = []

    for match in _NUMERIC_FIGURE_RE.finditer(cleaned):
        kind = match.lastgroup
        if kind is None:
            continue
        raw = match.group(0).strip()
        keys: set[str] = {raw.lower().replace(" ", "")}

        if kind == "date":
            keys.add(f"date:{raw}")
        elif kind == "multiplier":
            low = raw.lower()
            keys.add(f"mult:{low}")
            num_part = re.match(r"(\d+(?:[.,]\d+)?)", low)
            if num_part:
                val = _parse_numeric_magnitude(num_part.group(1))
                if val is not None:
                    keys.add(f"mult:{_fmt_float(val)}")
                    if "x" in low and low.endswith("x"):
                        keys.add(f"num:{_fmt_float(val)}")
        elif kind == "percent":
            num_part = re.search(r"\d+(?:[.,]\d+)?", raw)
            if num_part:
                val = _parse_numeric_magnitude(num_part.group(0))
                if val is not None:
                    keys.add(f"pct:{_fmt_float(val)}")
        elif kind == "currency":
            num_part = re.search(r"\d[\d.,]*", raw)
            suffix_part = re.search(
                r"(k|m|b|t|rb|ribu|jt|juta|miliar|triliun)\b", raw, re.IGNORECASE
            )
            if num_part:
                raw_num = num_part.group(0)
                val = _parse_numeric_magnitude(raw_num)
                if val is not None:
                    scale = (
                        _SCALE_MULTIPLIERS.get(suffix_part.group(1).lower(), 1.0)
                        if suffix_part
                        else 1.0
                    )
                    keys.add(f"cur:{_fmt_float(val * scale)}")
                    keys.add(f"num:{_fmt_float(val * scale)}")
                    # Also handle ID dot-thousands like "Rp 10.000" -> 10000
                    if raw_num.count(".") == 1 and len(raw_num.split(".")[1]) == 3:
                        alt = _parse_numeric_magnitude(raw_num.replace(".", ""))
                        if alt is not None:
                            keys.add(f"cur:{_fmt_float(alt * scale)}")
                            keys.add(f"num:{_fmt_float(alt * scale)}")
        else:  # plain number
            val = _parse_numeric_magnitude(raw)
            if val is not None:
                keys.add(f"num:{_fmt_float(val)}")
                # Allow ID dot-thousands like "10.000" -> 10000 as an alternate key
                if raw.count(".") == 1 and len(raw.split(".")[1]) == 3:
                    alt = _parse_numeric_magnitude(raw.replace(".", ""))
                    if alt is not None:
                        keys.add(f"num:{_fmt_float(alt)}")

        results.append(
            ExtractedNumber(
                raw=raw,
                kind=kind,  # type: ignore[arg-type]
                canonical_keys=frozenset(keys),
            )
        )
    return results


@dataclass
class AbstentionDecision:
    """Result of the confidence and abstention gate."""

    should_abstain: bool
    confidence_score: float
    reason: str | None = None


@dataclass
class VerificationResult:
    """Result of strict claim-level citation and numeric grounding verification."""

    faithfulness_score: float
    supported_claims: int
    total_claims: int
    citations: list[Citation]
    citation_precision: float = 1.0
    numeric_grounding_rate: float = 1.0
    violations: list[GroundingViolation] = field(default_factory=list)
    claim_audits: list[ClaimAudit] = field(default_factory=list)


class CitationNumericAuditor:
    """Strict auditor checking [doc_id] / [doc_id#chunk] citations and numeric figure grounding.

    Flags:
    - `UNCITED_CLAIM`: A factual claim sentence carries no citation tags.
    - `INVALID_CITATION`: A citation tag does not resolve to any retrieved chunk or document.
    - `UNSUPPORTED_NUMBER`: A currency, percentage, ROAS/multiplier, date, or numeric figure
      in a claim does not appear in its cited source chunk(s).
    """

    def audit(
        self,
        answer: str,
        hits: Sequence[RetrievalHit],
    ) -> VerificationResult:
        """Audit every claim sentence in `answer` against retrieved `hits`."""
        chunk_map: dict[str, RetrievalHit] = {h.chunk.citation_key: h for h in hits}
        doc_map: dict[str, list[RetrievalHit]] = {}
        for hit in hits:
            doc_map.setdefault(hit.chunk.doc_id, []).append(hit)

        raw_claims = self._split_answer_claims(answer)
        if not raw_claims:
            return VerificationResult(
                faithfulness_score=0.0,
                supported_claims=0,
                total_claims=0,
                citations=[],
                citation_precision=1.0,
                numeric_grounding_rate=1.0,
                violations=[],
                claim_audits=[],
            )

        claim_scores: list[float] = []
        supported_claims = 0
        citation_best_support: dict[str, float] = {}
        violations: list[GroundingViolation] = []
        claim_audits: list[ClaimAudit] = []

        total_emitted_citations = 0
        total_valid_citations = 0
        total_numbers_checked = 0
        total_numbers_grounded = 0

        for claim in raw_claims:
            cited_keys = _CITATION_TAG_RE.findall(claim)
            claim_body = _CITATION_TAG_RE.sub("", claim).strip()
            claim_tokens = content_tokens(claim_body)

            if not claim_tokens:
                continue

            claim_numbers = extract_numeric_figures(claim_body)
            extracted_raw_nums = [n.raw for n in claim_numbers]
            total_emitted_citations += len(cited_keys)

            valid_keys: list[str] = []
            invalid_keys: list[str] = []
            resolved_hits: list[RetrievalHit] = []
            resolved_hit_keys: set[str] = set()

            for key in cited_keys:
                if key in chunk_map:
                    valid_keys.append(key)
                    if key not in resolved_hit_keys:
                        resolved_hits.append(chunk_map[key])
                        resolved_hit_keys.add(key)
                elif "#" not in key and key in doc_map:
                    valid_keys.append(key)
                    for hit in doc_map[key]:
                        if hit.chunk.citation_key not in resolved_hit_keys:
                            resolved_hits.append(hit)
                            resolved_hit_keys.add(hit.chunk.citation_key)
                else:
                    invalid_keys.append(key)

            total_valid_citations += len(valid_keys)
            flags: list[AuditFlagType] = []

            if invalid_keys:
                flags.append("INVALID_CITATION")
                violations.append(
                    GroundingViolation(
                        code="INVALID_CITATION",
                        claim=claim_body,
                        detail=(
                            f"Citation(s) {invalid_keys} do not match any retrieved "
                            "document or chunk."
                        ),
                        cited_keys=invalid_keys,
                    )
                )

            if not cited_keys:
                flags.append("UNCITED_CLAIM")
                violations.append(
                    GroundingViolation(
                        code="UNCITED_CLAIM",
                        claim=claim_body,
                        detail="Claim sentence contains no [doc_id] or [doc_id#chunk] citation.",
                    )
                )

            if not resolved_hits:
                # Any numbers in an uncited or invalidly-cited claim are ungrounded
                unsupported_nums = extracted_raw_nums
                total_numbers_checked += len(claim_numbers)
                if unsupported_nums:
                    flags.append("UNSUPPORTED_NUMBER")
                    violations.append(
                        GroundingViolation(
                            code="UNSUPPORTED_NUMBER",
                            claim=claim_body,
                            detail=(
                                f"Numeric figure(s) {unsupported_nums} have no valid "
                                "cited source chunk."
                            ),
                            cited_keys=cited_keys,
                            unsupported_values=unsupported_nums,
                        )
                    )
                claim_scores.append(0.0)
                claim_audits.append(
                    ClaimAudit(
                        claim=claim_body,
                        cited_keys=cited_keys,
                        valid_citations=valid_keys,
                        invalid_citations=invalid_keys,
                        extracted_numbers=extracted_raw_nums,
                        unsupported_numbers=unsupported_nums,
                        support_score=0.0,
                        numeric_grounded=len(unsupported_nums) == 0,
                        flags=flags,
                    )
                )
                continue

            combined_source = " ".join(
                f"{h.chunk.title} {h.chunk.section} {h.chunk.text}" for h in resolved_hits
            )
            source_tokens = set(content_tokens(combined_source))
            matched = sum(1 for t in claim_tokens if t in source_tokens)
            token_precision = matched / len(claim_tokens)

            claim_ngrams = char_ngrams(claim_body, n=4)
            source_ngrams = char_ngrams(combined_source, n=4)
            char_containment = (
                len(claim_ngrams & source_ngrams) / len(claim_ngrams) if claim_ngrams else 0.0
            )
            lexical_support = min(1.0, 0.75 * token_precision + 0.25 * char_containment)

            # Strict numeric grounding verification against cited chunk(s)
            source_numbers = extract_numeric_figures(combined_source)
            source_num_keys: set[str] = set()
            for s_num in source_numbers:
                source_num_keys.update(s_num.canonical_keys)

            unsupported_nums = []
            for c_num in claim_numbers:
                total_numbers_checked += 1
                if c_num.canonical_keys & source_num_keys:
                    total_numbers_grounded += 1
                else:
                    unsupported_nums.append(c_num.raw)

            numeric_grounded = len(unsupported_nums) == 0
            if not numeric_grounded:
                flags.append("UNSUPPORTED_NUMBER")
                violations.append(
                    GroundingViolation(
                        code="UNSUPPORTED_NUMBER",
                        claim=claim_body,
                        detail=(
                            f"Numeric figure(s) {unsupported_nums} not grounded in "
                            f"cited chunk(s) {sorted(resolved_hit_keys)}."
                        ),
                        cited_keys=sorted(resolved_hit_keys),
                        unsupported_values=unsupported_nums,
                    )
                )

            # Composite claim support: penalize invalid citations & numeric hallucinations heavily
            support = lexical_support
            if invalid_keys:
                valid_ratio = len(valid_keys) / max(len(cited_keys), 1)
                support *= 0.5 + 0.5 * valid_ratio
            if not numeric_grounded and claim_numbers:
                grounded_ratio = (len(claim_numbers) - len(unsupported_nums)) / len(claim_numbers)
                support *= 0.35 * grounded_ratio

            support = round(max(0.0, min(1.0, support)), 4)
            claim_scores.append(support)

            if support >= 0.55 and numeric_grounded and not invalid_keys:
                supported_claims += 1

            for h in resolved_hits:
                ckey = h.chunk.citation_key
                prev = citation_best_support.get(ckey, 0.0)
                if support > prev:
                    citation_best_support[ckey] = support

            claim_audits.append(
                ClaimAudit(
                    claim=claim_body,
                    cited_keys=cited_keys,
                    valid_citations=valid_keys,
                    invalid_citations=invalid_keys,
                    extracted_numbers=extracted_raw_nums,
                    unsupported_numbers=unsupported_nums,
                    support_score=support,
                    numeric_grounded=numeric_grounded,
                    flags=flags,
                )
            )

        total_claims = len(claim_scores)
        faithfulness = round(sum(claim_scores) / total_claims, 4) if total_claims > 0 else 0.0
        citation_precision = (
            round(total_valid_citations / total_emitted_citations, 4)
            if total_emitted_citations > 0
            else (1.0 if total_claims == 0 else 0.0)
        )
        numeric_grounding_rate = (
            round(total_numbers_grounded / total_numbers_checked, 4)
            if total_numbers_checked > 0
            else 1.0
        )

        citations: list[Citation] = []
        for key, score in citation_best_support.items():
            chunk = chunk_map[key].chunk
            snippet = re.sub(r"\s+", " ", chunk.text).strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            citations.append(
                Citation(
                    citation_key=key,
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    title=chunk.title,
                    section=chunk.section,
                    page=chunk.page,
                    snippet=snippet,
                    support_score=round(score, 4),
                )
            )

        return VerificationResult(
            faithfulness_score=faithfulness,
            supported_claims=supported_claims,
            total_claims=total_claims,
            citations=citations,
            citation_precision=citation_precision,
            numeric_grounding_rate=numeric_grounding_rate,
            violations=violations,
            claim_audits=claim_audits,
        )

    @staticmethod
    def _split_answer_claims(answer: str) -> list[str]:
        """Split an answer with inline [doc#chunk] or [doc] citations into claim units."""
        text = normalize_text(answer).strip()
        if not text:
            return []
        # Split after citation tag followed by space/newline, or newline breaks
        parts = re.split(r"(?<=\])\s+(?=[A-Z0-9\-\*\"'])|\n+", text)
        claims: list[str] = []
        for part in parts:
            cleaned = part.strip()
            if len(cleaned) >= 12:
                # If a block has no citations at all, further split by sentence boundaries
                if not _CITATION_TAG_RE.search(cleaned):
                    sub_sents = split_sentences(cleaned)
                    if len(sub_sents) > 1:
                        claims.extend(sub_sents)
                        continue
                claims.append(cleaned)
        return claims or [text]


class GroundingEngine:
    """Computes evidence confidence, synthesizes grounded answers, and audits citations/numbers."""

    def __init__(
        self,
        *,
        min_confidence_threshold: float = 0.32,
        min_term_coverage: float = 0.22,
        min_dense_similarity: float = 0.16,
        max_answer_sentences: int = 4,
    ) -> None:
        self.min_confidence_threshold = min_confidence_threshold
        self.min_term_coverage = min_term_coverage
        self.min_dense_similarity = min_dense_similarity
        self.max_answer_sentences = max_answer_sentences
        self.auditor = CitationNumericAuditor()

    def evaluate_confidence(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        threshold_override: float | None = None,
    ) -> AbstentionDecision:
        """Decide whether retrieved evidence is sufficient or the engine must abstain."""
        threshold = (
            threshold_override
            if threshold_override is not None
            else self.min_confidence_threshold
        )

        if not hits:
            return AbstentionDecision(
                should_abstain=True,
                confidence_score=0.0,
                reason="No matching chunks were retrieved from the indexed knowledge base.",
            )

        top_window = hits[: min(3, len(hits))]
        top_hit = top_window[0]

        best_coverage = max(h.signals.term_coverage for h in top_window)
        best_dense = max(h.signals.dense_sim for h in top_window)
        top_coverage = top_hit.signals.term_coverage
        top_dense = top_hit.signals.dense_sim
        top_header = top_hit.signals.title_section_match
        top_phrase = top_hit.signals.phrase_boost

        # Mode-invariant evidence confidence score bounded to [0, 1]
        confidence = (
            0.40 * (0.7 * top_coverage + 0.3 * best_coverage)
            + 0.36 * (0.7 * top_dense + 0.3 * best_dense)
            + 0.14 * top_header
            + 0.10 * top_phrase
        )
        confidence = round(max(0.0, min(1.0, confidence)), 4)

        # Require at least some lexical OR strong semantic support
        q_tokens = content_tokens(query)
        has_zero_lexical = len(q_tokens) > 0 and best_coverage < 0.08
        weak_dual_signal = (
            best_coverage < self.min_term_coverage and best_dense < self.min_dense_similarity
        )

        if confidence < threshold or weak_dual_signal or (has_zero_lexical and best_dense < 0.28):
            reason = (
                f"Evidence confidence ({confidence:.2f}) fell below threshold ({threshold:.2f}) "
                f"with term_coverage={best_coverage:.2f} and dense_sim={best_dense:.2f}."
            )
            return AbstentionDecision(
                should_abstain=True,
                confidence_score=confidence,
                reason=reason,
            )

        return AbstentionDecision(
            should_abstain=False,
            confidence_score=confidence,
            reason=None,
        )

    @staticmethod
    def build_abstention_message(
        *,
        language: Literal["id", "en"],
        confidence: float,
        threshold: float,
    ) -> str:
        """Produce a transparent, non-hallucinatory abstention response in ID or EN."""
        if language == "id":
            return (
                "Maaf, saya tidak dapat menjawab pertanyaan ini secara akurat karena tidak ditemukan "
                "bukti yang cukup relevan di dalam basis pengetahuan yang terindeks "
                f"(skor kepercayaan bukti {confidence:.2f} di bawah ambang batas {threshold:.2f}). "
                "Silakan unggah dokumen terkait atau perjelas pertanyaan Anda agar sistem dapat "
                "memberikan jawaban bersumber sitasi tanpa berspekulasi."
            )
        return (
            "I cannot answer this question reliably because the indexed knowledge base does not "
            "contain sufficiently relevant supporting evidence "
            f"(evidence confidence {confidence:.2f} is below the required threshold {threshold:.2f}). "
            "To prevent hallucination, I have abstained rather than speculating. Please ingest the "
            "relevant source document or refine your query."
        )

    def synthesize_extractive_answer(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        language: Literal["id", "en"] = "en",
    ) -> str:
        """Synthesize a concise, strictly grounded answer with inline [doc_id#chunk_id] citations."""
        if not hits:
            return self.build_abstention_message(
                language=language,
                confidence=0.0,
                threshold=self.min_confidence_threshold,
            )

        q_tokens = content_tokens(query)
        q_set = set(q_tokens)
        q_bigrams = extract_bigrams(q_tokens)
        q_char = char_ngrams(query, n=4)
        prefers_numeric = bool(_NUMERIC_QUERY_RE.search(query))

        candidates: list[tuple[float, int, str, RetrievalHit]] = []
        top_hits = hits[: min(4, len(hits))]

        for rank_idx, hit in enumerate(top_hits):
            sentences = split_sentences(hit.chunk.text)
            if not sentences:
                sentences = [hit.chunk.text.strip()]

            rank_prior = 1.0 / (1.0 + 0.35 * rank_idx)
            for sent in sentences:
                clean_sent = re.sub(r"\s+", " ", sent).strip()
                if len(clean_sent) < 18:
                    continue
                s_tokens = content_tokens(clean_sent)
                if not s_tokens:
                    continue
                s_set = set(s_tokens)

                # Lexical recall of query concepts in this sentence
                q_overlap = len(q_set & s_set) / max(len(q_set), 1)
                s_bigrams = extract_bigrams(s_tokens)
                bg_overlap = (len(q_bigrams & s_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
                s_char = char_ngrams(clean_sent, n=4)
                c_overlap = (len(q_char & s_char) / max(len(q_char), 1)) if q_char else 0.0

                num_bonus = 0.10 if (prefers_numeric and _HAS_NUMBER_RE.search(clean_sent)) else 0.0
                # Mild preference for informative complete sentences (45..320 chars)
                len_bonus = 0.05 if 45 <= len(clean_sent) <= 320 else 0.0

                sent_score = (
                    0.46 * q_overlap
                    + 0.22 * c_overlap
                    + 0.14 * bg_overlap
                    + 0.18 * rank_prior * max(hit.signals.dense_sim, hit.rerank_score)
                    + num_bonus
                    + len_bonus
                )
                candidates.append((sent_score, rank_idx, clean_sent, hit))

        candidates.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, RetrievalHit]] = []
        selected_token_sets: list[set[str]] = []

        for score, _rank_idx, sent, hit in candidates:
            if len(selected) >= self.max_answer_sentences:
                break
            if selected and score < 0.16:
                break
            s_set = set(content_tokens(sent))
            # Avoid near-duplicate sentences across overlapping chunks
            is_dup = any(
                (len(s_set & prev) / max(len(s_set | prev), 1)) > 0.65
                for prev in selected_token_sets
            )
            if is_dup:
                continue
            selected.append((sent, hit))
            selected_token_sets.append(s_set)

        if not selected:
            first_hit = top_hits[0]
            fallback_snippet = re.sub(r"\s+", " ", first_hit.chunk.text).strip()[:280]
            selected = [(fallback_snippet, first_hit)]

        lines: list[str] = []
        for sent, hit in selected:
            clean = sent.rstrip()
            if clean[-1] not in ".!?":
                clean += "."
            # Strip existing bracketed citations if any to avoid nesting
            clean = _CITATION_TAG_RE.sub("", clean).strip()
            lines.append(f"{clean} [{hit.chunk.citation_key}]")

        return " ".join(lines)

    def verify_answer(
        self,
        answer: str,
        hits: Sequence[RetrievalHit],
    ) -> VerificationResult:
        """Audit every claim sentence for valid citations and numeric grounding."""
        return self.auditor.audit(answer, hits)

    @staticmethod
    def _split_answer_claims(answer: str) -> list[str]:
        """Backward-compatible wrapper around CitationNumericAuditor._split_answer_claims."""
        return CitationNumericAuditor._split_answer_claims(answer)
