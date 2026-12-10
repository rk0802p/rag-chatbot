"""
Regression and property-based tests for Phase 2 bug fixes.
"""

import os
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from hypothesis import given, settings as hyp_settings, strategies as st

from backend import (
    BM25Index,
    BuiltinSynthesizer,
    DocumentChunk,
    EmbeddingManager,
    FAISSVectorStore,
    LLMClient,
    RetrievalResult,
    TextChunker,
    extract_acronym_definitions,
    load_collection,
    query_pdf,
    save_collection,
    verify_citations,
)


# ============================================================================
# 1. verify_citations: 25+ table-driven cases including adversarial inputs
# ============================================================================

CITATION_CASES = [
    # (answer, retrieved_pages, expected_cited, expected_hallucinated, expected_valid)
    ("Fact [Page 2].", [2], [2], [], True),
    ("Fact [Page 2, 3].", [2, 3], [2, 3], [], True),
    ("Fact [Page 2, 3].", [2], [2, 3], [3], False),
    ("Fact [Pages 1-3].", [1, 2, 3], [1, 2, 3], [], True),
    ("Fact [Pages 1-3].", [1, 3], [1, 2, 3], [2], False),
    ("Fact [Page 2, Page 3].", [2, 3], [2, 3], [], True),
    ("Fact [Page 2, Page 3].", [3], [2, 3], [2], False),
    ("Fact [doc.pdf, Page 2].", [2], [2], [], True),
    ("Fact [doc.pdf, Pages 2-4].", [2, 3, 4], [2, 3, 4], [], True),
    ("Fact (Page 2).", [2], [2], [], True),
    ("Fact (Pages 2, 4).", [2, 4], [2, 4], [], True),
    ("Fact (Pages 1-3).", [1, 2], [1, 2, 3], [3], False),
    ("Fact [p. 2].", [2], [2], [], True),
    ("Fact [p.2].", [2], [2], [], True),
    ("Fact [pp. 2-4].", [2, 3, 4], [2, 3, 4], [], True),
    ("Fact (p. 5).", [5], [5], [], True),
    ("See Pages 2 and 4 for details.", [2, 4], [2, 4], [], True),
    ("See Pages 2 and 4 for details.", [2], [2, 4], [4], False),
    ("See Page 7 for details.", [7], [7], [], True),
    ("In [2024], revenue grew.", [1], [], [], True),
    ("Footnote [1] and [2] are unrelated.", [3], [], [], True),
    ("Array index items[0] and items[99].", [1], [], [], True),
    ("Year (2025) and version [1.2.3].", [1], [], [], True),
    ("Combined [2024] report [Page 2, 5] and Pages 6-7.", [2, 5, 6, 7], [2, 5, 6, 7], [], True),
    ("Adversarial range [Pages 1-1000000] ignored or capped.", [1], [], [], True),
    ("En-dash range [Pages 2\u20134].", [2, 3, 4], [2, 3, 4], [], True),
    ("Multiple [Page 1] and (Page 3) and [p. 4].", [1, 3, 4], [1, 3, 4], [], True),
]


@pytest.mark.parametrize(
    "answer,retrieved_pages,expected_cited,expected_hallucinated,expected_valid",
    CITATION_CASES,
)
def test_verify_citations_table(
    answer, retrieved_pages, expected_cited, expected_hallucinated, expected_valid
):
    results = [
        RetrievalResult(
            chunk=DocumentChunk(
                text=f"Chunk on page {p}",
                chunk_id=f"d_p{p}_c0",
                document_id="d",
                document_name="doc.pdf",
                page_number=p,
                chunk_index=i,
            ),
            score=0.9,
        )
        for i, p in enumerate(retrieved_pages)
    ]
    info = verify_citations(answer, results)
    assert info["cited_pages"] == expected_cited
    assert info["hallucinated_citations"] == expected_hallucinated
    assert info["is_valid"] is expected_valid


# ============================================================================
# 2. BuiltinSynthesizer honest citation_validation status
# ============================================================================

def test_builtin_synthesizer_citation_status_not_fake_verified():
    chunk = DocumentChunk(
        text="Nebula uses Multi-Raft consensus for replication.",
        chunk_id="d_p1_c0",
        document_id="d",
        document_name="doc.pdf",
        page_number=1,
        chunk_index=0,
    )
    resp = BuiltinSynthesizer.synthesize_answer(
        "What consensus protocol is used?",
        [RetrievalResult(chunk=chunk, score=0.8)],
    )
    assert resp.citation_validation is not None
    assert resp.citation_validation.get("status") == "not_applicable_extractive"
    assert resp.citation_validation.get("is_valid") is None

    empty_resp = BuiltinSynthesizer.synthesize_answer("Anything", [])
    assert empty_resp.is_grounded is False
    assert empty_resp.citation_validation.get("status") == "not_applicable_extractive"


# ============================================================================
# 3. Conversational retrieval: query condensation (LLM + heuristic)
# ============================================================================

def test_query_condensation_with_mocked_llm():
    chunks = [
        DocumentChunk(
            text="Project Nebula uses Multi-Raft for consensus.",
            chunk_id="d_p1_c0",
            document_id="d",
            document_name="doc.pdf",
            page_number=1,
            chunk_index=0,
        ),
        DocumentChunk(
            text="End-to-end p99 latency is 4.8 milliseconds under 1.2M QPS.",
            chunk_id="d_p2_c0",
            document_id="d",
            document_name="doc.pdf",
            page_number=2,
            chunk_index=1,
        ),
    ]
    embs = EmbeddingManager.encode_texts([c.text for c in chunks])
    store = FAISSVectorStore(dimension=embs.shape[1])
    store.add_chunks(chunks, embs)

    mock_openai = MagicMock()
    rewrite_completion = MagicMock()
    rewrite_completion.choices = [
        MagicMock(message=MagicMock(content="What is the p99 latency of Project Nebula?"))
    ]
    answer_completion = MagicMock()
    answer_completion.choices = [
        MagicMock(message=MagicMock(content="The p99 latency is 4.8 milliseconds [Page 2]."))
    ]
    mock_openai.chat.completions.create.side_effect = [rewrite_completion, answer_completion]

    client = LLMClient(api_key="sk-mock")
    history = [
        {"role": "user", "content": "Tell me about Project Nebula."},
        {"role": "assistant", "content": "Project Nebula uses Multi-Raft for consensus [Page 1]."},
    ]
    with patch.object(client, "_get_client", return_value=mock_openai):
        resp = query_pdf(
            question="What about its latency?",
            vector_store=store,
            llm_client=client,
            chat_history=history,
            score_threshold=0.0,
            answerability_threshold=0.0,
        )

    assert resp.rewritten_query == "What is the p99 latency of Project Nebula?"
    assert resp.sources[0].chunk.page_number == 2
    # First call should be condensation at temperature=0
    first_call_kwargs = mock_openai.chat.completions.create.call_args_list[0][1]
    assert first_call_kwargs["temperature"] == 0


def test_query_condensation_builtin_heuristic():
    chunks = [
        DocumentChunk(
            text="Project Nebula achieves 1.2M QPS with 4.8ms p99 latency.",
            chunk_id="d_p1_c0",
            document_id="d",
            document_name="doc.pdf",
            page_number=1,
            chunk_index=0,
        ),
        DocumentChunk(
            text="Unrelated section about chocolate cake recipes and baking.",
            chunk_id="d_p2_c0",
            document_id="d",
            document_name="doc.pdf",
            page_number=2,
            chunk_index=1,
        ),
    ]
    embs = EmbeddingManager.encode_texts([c.text for c in chunks])
    store = FAISSVectorStore(dimension=embs.shape[1])
    store.add_chunks(chunks, embs)

    client = LLMClient(api_key=None)
    history = [
        {"role": "user", "content": "What throughput does Project Nebula achieve?"},
        {"role": "assistant", "content": "1.2M QPS"},
    ]
    with patch.dict(os.environ, {}, clear=True):
        resp = query_pdf(
            question="What about its latency?",
            vector_store=store,
            llm_client=client,
            chat_history=history,
            score_threshold=0.0,
            answerability_threshold=0.0,
        )

    assert resp.rewritten_query is not None
    assert "Project Nebula" in resp.rewritten_query
    assert "latency" in resp.rewritten_query.lower()


# ============================================================================
# 4. Path-traversal safe collections
# ============================================================================

def test_collections_reject_path_traversal(tmp_path):
    chunk = DocumentChunk(
        text="Test chunk",
        chunk_id="c1",
        document_id="d1",
        document_name="doc.pdf",
        page_number=1,
        chunk_index=0,
    )
    embs = EmbeddingManager.encode_texts([chunk.text])
    store = FAISSVectorStore(dimension=embs.shape[1])
    store.add_chunks([chunk], embs)

    base_dir = str(tmp_path / "collections")
    for bad_name in ["../escape", "..\\escape", "..", ".", "a/b", "a\\b", ""]:
        with pytest.raises(ValueError):
            save_collection(store, bad_name, base_dir=base_dir)
        with pytest.raises(ValueError):
            load_collection(bad_name, base_dir=base_dir)


# ============================================================================
# 5. Acronym extractor false positives & newline bleed
# ============================================================================

def test_extract_acronym_definitions_precision():
    text = (
        "Call Us Today (ASAP) for support.\n"
        "Data Mining and Predictive Modeling (DMPM)\n"
        "Note: DBSCAN (Density-Based Spatial Clustering of Applications with Noise) is covered.\n"
        "PCA: Principal Component Analysis\nNote: extra trailing line"
    )
    defs = extract_acronym_definitions(text)
    assert "asap" not in defs
    assert defs.get("dmpm") == "Data Mining and Predictive Modeling"
    assert defs.get("dbscan") == "Density-Based Spatial Clustering of Applications with Noise"
    assert defs.get("pca") == "Principal Component Analysis"
    assert "\n" not in defs.get("pca", "")


# ============================================================================
# 6. BM25 tokenization fixes
# ============================================================================

def test_bm25_tokenization_preserves_status_and_formatted_numbers():
    tokens = BM25Index.tokenize("Check system status, analysis, 1,200,000 QPS, v1.3, and ERR_WAL_304.")
    assert "status" in tokens
    assert "statu" not in tokens
    assert "analysis" in tokens
    assert "analysi" not in tokens
    assert "1,200,000" in tokens or "1200000" in tokens
    assert "1.3" in tokens or "v1.3" in tokens
    assert "err_wal_304" in tokens


# ============================================================================
# 7. Embedding dimension derived from model
# ============================================================================

def test_embedding_manager_empty_texts_derives_dimension():
    dim = EmbeddingManager.get_dimension()
    assert isinstance(dim, int) and dim > 0
    empty = EmbeddingManager.encode_texts([])
    assert empty.shape == (0, dim)


# ============================================================================
# 8. TextChunker property-based tests (Hypothesis)
# ============================================================================

@hyp_settings(max_examples=60, deadline=None)
@given(
    text=st.text(
        alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
        min_size=1,
        max_size=1500,
    ),
    chunk_size=st.integers(min_value=40, max_value=300),
    overlap=st.integers(min_value=0, max_value=30),
)
def test_text_chunker_properties(text, chunk_size, overlap):
    chunks = TextChunker.recursive_split_text(text, chunk_size=chunk_size, overlap=overlap)
    stripped = text.strip()
    if not stripped:
        assert chunks == []
        return

    assert len(chunks) >= 1
    for c in chunks:
        assert len(c) > 0
        assert len(c) <= chunk_size

    # Every non-whitespace character of source appears in some chunk
    source_compact = "".join(stripped.split())
    chunks_compact = "".join("".join(c.split()) for c in chunks)
    # Every character in source_compact must appear in chunks_compact in order (subsequence)
    idx = 0
    for ch in source_compact:
        pos = chunks_compact.find(ch, idx)
        assert pos != -1, f"Missing char {ch!r} from chunks"
        idx = pos + 1


# ============================================================================
# 9. Frontend helpers: history deduplication, doc_stats, XSS escaping, session isolation
# ============================================================================

def test_build_llm_history_excludes_duplicate_current_question():
    from ui_helpers import build_llm_history

    messages = [
        {"role": "user", "content": "What is Nebula?"},
        {"role": "assistant", "content": "A stream engine.", "sources": [{"score": 0.9}]},
        {"role": "user", "content": "What is its latency?"},
    ]
    history = build_llm_history(messages, current_question="What is its latency?")
    assert len(history) == 2
    assert history[-1] == {"role": "assistant", "content": "A stream engine."}
    assert all("sources" not in turn for turn in history)


def test_compute_doc_stats_populates_counts():
    from ui_helpers import compute_doc_stats

    assert compute_doc_stats(None) == {"chunks": 0, "documents": 0}
    chunk = DocumentChunk(
        text="Sample text",
        chunk_id="d1_p1_c0",
        document_id="d1",
        document_name="doc.pdf",
        page_number=1,
        chunk_index=0,
    )
    embs = EmbeddingManager.encode_texts([chunk.text])
    store = FAISSVectorStore(dimension=embs.shape[1])
    store.add_chunks([chunk], embs)
    assert compute_doc_stats(store) == {"chunks": 1, "documents": 1}


@pytest.mark.parametrize(
    "malicious_text",
    [
        '<script>alert("xss")</script>',
        '<img src=x onerror="fetch(\'https://evil.test\')">',
        '**Bold** <svg onload=alert(1)> [link](javascript:alert(1))',
    ],
)
def test_format_citation_html_escapes_injection(malicious_text):
    from ui_helpers import format_citation_html

    rendered = format_citation_html(
        idx=1,
        page_number=2,
        score=0.912,
        chunk_id='<script>id</script>',
        text=malicious_text,
    )
    assert "<script>" not in rendered
    assert "<img " not in rendered
    assert "<svg " not in rendered
    assert "&lt;" in rendered


def test_session_collections_dir_isolation_and_traversal(tmp_path):
    from ui_helpers import get_session_collections_dir

    base = str(tmp_path / "collections")
    s1 = get_session_collections_dir("sess_abc123", base_dir=base)
    s2 = get_session_collections_dir("sess_xyz789", base_dir=base)
    assert s1 != s2
    assert os.path.realpath(s1).startswith(os.path.realpath(base))
    with pytest.raises(ValueError):
        get_session_collections_dir("../escape", base_dir=base)


# ============================================================================
# 10. Answerability gate regression tests (refusal vs pass-through)
# ============================================================================

def test_answerability_gate_refusal_and_passthrough():
    chunk = DocumentChunk(
        text="Project Nebula uses Multi-Raft consensus with 150ms heartbeats and achieves 1.2M QPS.",
        chunk_id="g_p1_c0",
        document_id="g1",
        document_name="spec.pdf",
        page_number=1,
        chunk_index=0,
    )
    embs = EmbeddingManager.encode_texts([chunk.text])
    store = FAISSVectorStore(dimension=embs.shape[1])
    store.add_chunks([chunk], embs)

    # 1. Near-miss unanswerable question should abstain in both built-in and LLM modes
    builtin_client = LLMClient(api_key=None)
    with patch.dict(os.environ, {}, clear=True):
        low_resp = query_pdf(
            question="Who is the chief financial officer of Project Nebula?",
            vector_store=store,
            llm_client=builtin_client,
            answerability_threshold=0.65,
        )
    assert low_resp.abstained is True
    assert low_resp.is_grounded is False
    assert "does not contain sufficient information" in low_resp.answer.lower()

    mock_openai = MagicMock()
    llm_client = LLMClient(api_key="sk-mock")
    with patch.object(llm_client, "_get_client", return_value=mock_openai):
        low_llm_resp = query_pdf(
            question="Who is the chief financial officer of Project Nebula?",
            vector_store=store,
            llm_client=llm_client,
            answerability_threshold=0.65,
        )
    assert low_llm_resp.abstained is True
    mock_openai.chat.completions.create.assert_not_called()

    # 2. High-confidence answerable question should pass through
    with patch.dict(os.environ, {}, clear=True):
        ok_resp = query_pdf(
            question="What consensus protocol and heartbeat interval does Project Nebula use?",
            vector_store=store,
            llm_client=builtin_client,
            answerability_threshold=0.65,
        )
    assert ok_resp.abstained is False
    assert ok_resp.is_grounded is True
    assert "Multi-Raft" in ok_resp.answer


def test_settings_loads_frozen_json(monkeypatch) -> None:
    from settings import load_settings

    for var in (
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RAG_RETRIEVAL_MODE",
        "RAG_RERANK",
        "RAG_ANSWERABILITY_THRESHOLD",
    ):
        monkeypatch.delenv(var, raising=False)

    loaded = load_settings()
    assert loaded.chunk_size == 1200
    assert loaded.chunk_overlap == 225
    assert loaded.retrieval_mode == "hybrid"
    assert loaded.rerank is False
    assert loaded.hybrid_weights == (0.45, 0.4, 0.15)
    assert loaded.answerability_threshold == 0.65


def test_settings_env_overrides_frozen_json(monkeypatch) -> None:
    from settings import load_settings

    monkeypatch.setenv("CHUNK_SIZE", "512")
    monkeypatch.setenv("CHUNK_OVERLAP", "64")
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "rrf")
    monkeypatch.setenv("RAG_RERANK", "true")
    monkeypatch.setenv("RAG_ANSWERABILITY_THRESHOLD", "0.55")

    loaded = load_settings()
    assert loaded.chunk_size == 512
    assert loaded.chunk_overlap == 64
    assert loaded.retrieval_mode == "rrf"
    assert loaded.rerank is True
    assert loaded.answerability_threshold == 0.55


def test_settings_missing_and_malformed_frozen_json_fallback(tmp_path, monkeypatch, caplog) -> None:
    from settings import load_settings

    for var in ("CHUNK_SIZE", "CHUNK_OVERLAP", "RAG_RETRIEVAL_MODE", "RAG_RERANK", "RAG_ANSWERABILITY_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)

    missing_path = tmp_path / "does_not_exist.json"
    with caplog.at_level("WARNING"):
        fallback_missing = load_settings(frozen_path=missing_path)
    assert fallback_missing.chunk_size == 800
    assert fallback_missing.chunk_overlap == 150
    assert "not found" in caplog.text.lower()

    caplog.clear()
    bad_path = tmp_path / "bad_frozen.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        fallback_bad = load_settings(frozen_path=bad_path)
    assert fallback_bad.chunk_size == 800
    assert fallback_bad.chunk_overlap == 150
    assert "failed to parse" in caplog.text.lower()


def test_query_pdf_forwards_retrieval_mode_to_similarity_search() -> None:
    store = MagicMock(spec=FAISSVectorStore)
    store.similarity_search.return_value = []
    client = LLMClient(api_key=None)

    with patch("backend.EmbeddingManager.encode_query", return_value=np.zeros((1, 384), dtype=np.float32)):
        query_pdf(
            question="What is the protocol?",
            vector_store=store,
            llm_client=client,
            mode="rrf",
        )

    store.similarity_search.assert_called_once()
    _, kwargs = store.similarity_search.call_args
    assert kwargs["mode"] == "rrf"


def test_settings_invalid_retrieval_mode_falls_back_with_warning(monkeypatch, caplog) -> None:
    from settings import load_settings

    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "invalid_mode")
    with caplog.at_level("WARNING"):
        loaded = load_settings()
    assert loaded.retrieval_mode == "hybrid"
    assert "invalid rag_retrieval_mode" in caplog.text.lower()


def test_rerank_preserves_first_stage_score_and_gate_decision() -> None:
    from backend import RerankerManager

    chunk_high = DocumentChunk(
        text="Project Nebula uses Multi-Raft consensus with 150ms heartbeats.",
        chunk_id="c1",
        document_id="doc1",
        document_name="nebula.pdf",
        page_number=1,
        chunk_index=0,
    )
    chunk_low = DocumentChunk(
        text="Secondary note about deployment.",
        chunk_id="c2",
        document_id="doc1",
        document_name="nebula.pdf",
        page_number=2,
        chunk_index=1,
    )

    # (b) first_stage_score is preserved after RerankerManager.rerank
    first_stage_items = [
        RetrievalResult(chunk=chunk_high, score=0.72, first_stage_score=0.72),
        RetrievalResult(chunk=chunk_low, score=0.55, first_stage_score=0.55),
    ]
    fake_reranker = MagicMock()
    # Give chunk_low a higher logit so reranking reorders them
    fake_reranker.predict.return_value = [0.2, 2.5]
    with patch.object(RerankerManager, "get_reranker", return_value=fake_reranker):
        reranked = RerankerManager.rerank("consensus", first_stage_items, top_k=2)

    assert reranked[0].chunk.chunk_id == "c2"
    assert reranked[0].first_stage_score == 0.55
    assert reranked[0].score > 0.9
    assert reranked[1].chunk.chunk_id == "c1"
    assert reranked[1].first_stage_score == 0.72

    # (a) Same retrieval gives same abstain/answer decision for rerank=True vs rerank=False
    store = MagicMock(spec=FAISSVectorStore)
    store.similarity_search.side_effect = lambda **kw: reranked if kw.get("rerank") else first_stage_items
    client = LLMClient(api_key=None)
    with patch("backend.EmbeddingManager.encode_query", return_value=np.zeros((1, 384), dtype=np.float32)):
        resp_no_rerank = query_pdf(
            question="What consensus does Nebula use?",
            vector_store=store,
            llm_client=client,
            rerank=False,
            answerability_threshold=0.65,
        )
        resp_rerank = query_pdf(
            question="What consensus does Nebula use?",
            vector_store=store,
            llm_client=client,
            rerank=True,
            answerability_threshold=0.65,
        )
    assert resp_no_rerank.abstained is False
    assert resp_rerank.abstained is False

    # (c) Reranker score > 0.65 but first-stage score < 0.65 still abstains
    low_first_stage = [RetrievalResult(chunk=chunk_low, score=0.50, first_stage_score=0.50)]
    fake_reranker.predict.return_value = [3.0]  # sigmoid(3.0) ~= 0.9526 > 0.65
    with patch.object(RerankerManager, "get_reranker", return_value=fake_reranker):
        reranked_low = RerankerManager.rerank("off topic", low_first_stage, top_k=1)
    assert reranked_low[0].score > 0.9
    assert reranked_low[0].first_stage_score == 0.50

    store.similarity_search.side_effect = None
    store.similarity_search.return_value = reranked_low
    with patch("backend.EmbeddingManager.encode_query", return_value=np.zeros((1, 384), dtype=np.float32)):
        abstain_resp = query_pdf(
            question="Off-topic question?",
            vector_store=store,
            llm_client=client,
            rerank=True,
            answerability_threshold=0.65,
        )
    assert abstain_resp.abstained is True
    assert abstain_resp.is_grounded is False


def test_rerank_gate_uses_same_top_k_first_stage_pool():
    """
    When rerank=True fetches a larger candidate pool (e.g. candidate_k > top_k) and
    demotes the top first-stage hit out of the final top_k, the answerability gate
    must still evaluate the same top_k first-stage pool as rerank=False.
    """
    store = FAISSVectorStore(dimension=4)
    chunks = [
        DocumentChunk(chunk_id="c1", document_id="doc1", document_name="s.pdf", page_number=1, chunk_index=0, text="alpha consensus protocol"),
        DocumentChunk(chunk_id="c2", document_id="doc1", document_name="s.pdf", page_number=2, chunk_index=1, text="beta storage engine"),
        DocumentChunk(chunk_id="c3", document_id="doc1", document_name="s.pdf", page_number=3, chunk_index=2, text="gamma network layer"),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.4, 0.9, 0.0, 0.0],
            [0.3, 0.95, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    store.add_chunks(chunks, embeddings)

    query_vec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    fake_reranker = MagicMock()
    # Cross-encoder demotes c1 (-2.0) below c2 (3.0) and c3 (2.5)
    fake_reranker.predict.return_value = [-2.0, 3.0, 2.5]

    client = LLMClient(api_key=None)
    with patch("backend.EmbeddingManager.encode_query", return_value=query_vec), patch(
        "backend.EmbeddingManager.encode_texts",
        side_effect=lambda texts: np.ones((len(texts), 4), dtype=np.float32),
    ), patch(
        "backend.RerankerManager.get_reranker", return_value=fake_reranker
    ):
        resp_no_rerank = query_pdf(
            question="alpha consensus protocol",
            vector_store=store,
            top_k=1,
            score_threshold=0.0,
            llm_client=client,
            mode="dense",
            rerank=False,
            answerability_threshold=0.65,
        )
        resp_rerank = query_pdf(
            question="alpha consensus protocol",
            vector_store=store,
            top_k=1,
            score_threshold=0.0,
            llm_client=client,
            mode="dense",
            rerank=True,
            answerability_threshold=0.65,
        )

    assert resp_no_rerank.sources[0].chunk.chunk_id == "c1"
    assert resp_rerank.sources[0].chunk.chunk_id == "c2"
    assert resp_no_rerank.abstained is False
    assert resp_rerank.abstained is False
    assert resp_rerank.sources[0].pool_max_first_stage_score == resp_no_rerank.sources[0].first_stage_score


def test_condense_query_elliptical_starters_and_standalone_guard():
    """
    Offline condense_query() rewrites short (<=6 words), deictic/pronoun, or
    anaphoric ("a specific one") follow-ups while leaving >6-word standalone
    questions (including "Which method..." / "Which one..." / "What about...")
    unchanged.
    """
    from backend import condense_query

    client = LLMClient(api_key=None)
    history = [
        {"role": "user", "content": "How does RAGAS evaluate generated answers?"},
        {"role": "assistant", "content": "It uses faithfulness and answer relevance."},
    ]

    # Elliptical follow-ups (<=6 words, pronoun/deictic, or "a specific one") should be condensed
    for q in [
        "Which method?",
        "What about its latency?",
        "What about the second stage?",
        "Which option is faster?",
        "Which approach does this framework use for chunking?",
        "Which method does it use for faithfulness?",
        "How do I disable a specific one at invocation time?",
    ]:
        rewritten = condense_query(q, chat_history=history, llm_client=client)
        assert rewritten.startswith("How does RAGAS evaluate generated answers?")
        assert q in rewritten

    # Standalone >6-word questions (without deictic/pronoun terms) must NOT be rewritten
    for standalone in [
        "Which method does NIST CSF 2.0 recommend for supply chain?",
        "Which method in the paper handles long contexts?",
        "Which one of the RAGAS metrics measures factual consistency?",
        "Which one of the Federal Reserve targets applies to inflation?",
        "Which model in the benchmark achieves the lowest perplexity?",
        "What about Federal Reserve policy in the 2024 report?",
        "What about NIST SP 800-53 controls for access?",
    ]:
        assert condense_query(standalone, chat_history=history, llm_client=client) == standalone
        assert condense_query(standalone, chat_history=None, llm_client=client) == standalone


def test_gate_invariance_rerank_false_all_four_modes():
    """
    With rerank=False, the new gate_score in query_pdf() equals the old
    retrieved_results[0].score for all four retrieval modes (dense, bm25, rrf, hybrid),
    so held-out RESULTS.md numbers remain valid without re-running the test split.
    """
    from unittest.mock import patch
    from backend import DocumentChunk, FAISSVectorStore, LLMClient, query_pdf

    store = FAISSVectorStore(dimension=4)
    chunks = [
        DocumentChunk(
            text="alpha consensus protocol achieves sub-second finality",
            chunk_id="c1",
            document_id="doc1",
            document_name="doc1.pdf",
            page_number=1,
            chunk_index=0,
        ),
        DocumentChunk(
            text="beta storage engine uses immutable segments",
            chunk_id="c2",
            document_id="doc1",
            document_name="doc1.pdf",
            page_number=2,
            chunk_index=1,
        ),
    ]
    embeddings = np.array(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add_chunks(chunks, embeddings)

    q_vec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    client = LLMClient(api_key=None)

    for mode in ("dense", "bm25", "rrf", "hybrid"):
        results = store.similarity_search(
            query_embedding=q_vec,
            query_text="alpha consensus protocol",
            top_k=2,
            score_threshold=0.0,
            mode=mode,
            rerank=False,
        )
        assert results, f"Expected results for mode={mode}"
        assert all(r.pool_max_first_stage_score is None for r in results)
        assert all(r.first_stage_score == r.score for r in results)

        gate_score = max(
            float(
                r.pool_max_first_stage_score
                if r.pool_max_first_stage_score is not None
                else (r.first_stage_score if r.first_stage_score is not None else r.score)
            )
            for r in results
        )
        old_score = results[0].score
        assert gate_score == old_score

        with patch("backend.EmbeddingManager.encode_query", return_value=q_vec), patch(
            "backend.EmbeddingManager.encode_texts",
            side_effect=lambda texts: np.ones((len(texts), 4), dtype=np.float32),
        ):
            pass_resp = query_pdf(
                question="alpha consensus protocol",
                vector_store=store,
                top_k=2,
                score_threshold=0.0,
                llm_client=client,
                mode=mode,
                rerank=False,
                answerability_threshold=old_score,
            )
            abstain_resp = query_pdf(
                question="alpha consensus protocol",
                vector_store=store,
                top_k=2,
                score_threshold=0.0,
                llm_client=client,
                mode=mode,
                rerank=False,
                answerability_threshold=old_score + 0.001,
            )
        assert pass_resp.abstained is False
        assert abstain_resp.abstained is True
