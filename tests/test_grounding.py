"""Unit tests for strict citation grounding, faithfulness verification, and abstention."""

from __future__ import annotations

import pytest

from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.schemas import QueryRequest


@pytest.mark.asyncio
async def test_grounded_answer_contains_valid_inline_citations(
    populated_engine: HybridRAGEngine,
) -> None:
    resp = await populated_engine.query(
        QueryRequest(
            query="Berapa batas waktu notifikasi kebocoran data pribadi menurut UU PDP?",
            mode="hybrid",
            top_k=5,
        )
    )
    assert resp.abstained is False
    assert resp.language == "id"
    assert resp.faithfulness_score >= 0.90
    assert resp.supported_claims == resp.total_claims
    assert resp.total_claims >= 1
    assert len(resp.citations) >= 1
    assert any(c.doc_id == "uu_pdp_ringkasan" for c in resp.citations)
    assert "3x24" in resp.answer or "72 jam" in resp.answer
    for cite in resp.citations:
        assert f"[{cite.citation_key}]" in resp.answer


@pytest.mark.asyncio
async def test_automatic_abstention_on_out_of_domain_queries(
    populated_engine: HybridRAGEngine,
) -> None:
    resp_id = await populated_engine.query(
        QueryRequest(
            query="Bagaimana resep tradisional membuat rendang daging sapi khas Padang?",
            mode="hybrid",
            top_k=5,
        )
    )
    assert resp_id.abstained is True
    assert resp_id.language == "id"
    assert resp_id.citations == []
    assert "tidak dapat menjawab" in resp_id.answer.lower()
    assert resp_id.abstention_reason is not None

    resp_en = await populated_engine.query(
        QueryRequest(
            query="Who won the FIFA World Cup 2022 final in Qatar?",
            mode="hybrid",
            top_k=5,
        )
    )
    assert resp_en.abstained is True
    assert resp_en.language == "en"
    assert resp_en.citations == []
    assert "abstained" in resp_en.answer.lower()


def test_faithfulness_verifier_penalizes_hallucinated_and_uncited_claims(
    populated_engine: HybridRAGEngine,
) -> None:
    hits = populated_engine.retriever.retrieve(
        "What PSI thresholds define critical data drift?",
        mode="hybrid",
        top_k=3,
    )
    valid_key = hits[0].chunk.citation_key

    # 1. Completely uncited answer -> 0.0 faithfulness
    uncited = populated_engine.grounding.verify_answer(
        "Critical data drift occurs when PSI exceeds 0.25 and pages the on-call engineer.",
        hits,
    )
    assert uncited.faithfulness_score == 0.0
    assert uncited.supported_claims == 0

    # 2. Fabricated claim with a real citation tag -> low faithfulness
    hallucinated = populated_engine.grounding.verify_answer(
        f"Bananas grow on tropical volcanic islands with purple moonlight [{valid_key}].",
        hits,
    )
    assert hallucinated.faithfulness_score < 0.35
    assert hallucinated.supported_claims == 0


def test_auditor_flags_unsupported_numbers_currency_percent_roas_and_dates() -> None:
    from hybrid_rag.grounding import CitationNumericAuditor, extract_numeric_figures
    from hybrid_rag.schemas import Chunk, RetrievalHit

    source_chunk = Chunk(
        chunk_id="c001",
        doc_id="q4_finance",
        title="Q4 Marketing & Revenue Report",
        section="Performance",
        text=(
            "As of 2025-12-31, campaign spend was $1,250.50 (Rp 20.000.000) achieving "
            "a 4.2x ROAS and 18.5% conversion rate."
        ),
    )
    hits = [RetrievalHit(chunk=source_chunk, rank=1, score=0.92)]
    auditor = CitationNumericAuditor()

    # Verify structured extraction covers date, currency, multiplier/ROAS, percent
    extracted = extract_numeric_figures(source_chunk.text)
    kinds = {e.kind for e in extracted}
    assert {"date", "currency", "multiplier", "percent"}.issubset(kinds)

    # 1. Fully grounded claim with valid [doc_id#chunk] citation -> zero violations
    good_answer = (
        "On 2025-12-31, campaign spend reached $1,250.50 with 4.2x ROAS "
        "and 18.5% conversion rate [q4_finance#c001]."
    )
    good_res = auditor.audit(good_answer, hits)
    assert good_res.violations == []
    assert good_res.numeric_grounding_rate == 1.0
    assert good_res.citation_precision == 1.0
    assert good_res.faithfulness_score >= 0.70
    assert good_res.supported_claims == 1

    # 2. Doc-level [doc_id] citation is also accepted as valid
    doc_cite_res = auditor.audit(
        "Campaign spend was Rp 20.000.000 achieving 4.2x ROAS [q4_finance].",
        hits,
    )
    assert doc_cite_res.violations == []
    assert doc_cite_res.citation_precision == 1.0
    assert doc_cite_res.numeric_grounding_rate == 1.0

    # 3. Numeric hallucination (wrong currency, percentage, ROAS, and date) -> UNSUPPORTED_NUMBER
    bad_num_answer = (
        "On 2026-01-15, campaign spend reached $9,999 with 8.5x ROAS "
        "and 42% conversion rate [q4_finance#c001]."
    )
    bad_num_res = auditor.audit(bad_num_answer, hits)
    violation_codes = [v.code for v in bad_num_res.violations]
    assert "UNSUPPORTED_NUMBER" in violation_codes
    assert bad_num_res.numeric_grounding_rate == 0.0
    assert bad_num_res.faithfulness_score < 0.25
    assert bad_num_res.supported_claims == 0
    assert len(bad_num_res.claim_audits[0].unsupported_numbers) == 4


def test_auditor_flags_invalid_citation_and_uncited_claim() -> None:
    from hybrid_rag.grounding import CitationNumericAuditor
    from hybrid_rag.schemas import Chunk, RetrievalHit

    source_chunk = Chunk(
        chunk_id="c000",
        doc_id="policy",
        title="Retention Policy",
        section="Logs",
        text="Audit logs are retained for 365 days in immutable storage.",
    )
    hits = [RetrievalHit(chunk=source_chunk, rank=1, score=0.90)]
    auditor = CitationNumericAuditor()

    # Invalid citation tag
    invalid_res = auditor.audit(
        "Audit logs are retained for 365 days [nonexistent_doc#c999].",
        hits,
    )
    codes = {v.code for v in invalid_res.violations}
    assert "INVALID_CITATION" in codes
    assert "UNSUPPORTED_NUMBER" in codes
    assert invalid_res.citation_precision == 0.0
    assert invalid_res.faithfulness_score == 0.0

    # Uncited factual claim
    uncited_res = auditor.audit(
        "Audit logs are retained for 365 days in immutable storage.",
        hits,
    )
    uncited_codes = {v.code for v in uncited_res.violations}
    assert "UNCITED_CLAIM" in uncited_codes
    assert "UNSUPPORTED_NUMBER" in uncited_codes
    assert uncited_res.faithfulness_score == 0.0
