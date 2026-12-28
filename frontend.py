"""
Streamlit Web Interface for RAG Chatbot.

Provides a robust, multi-turn conversational UI for chatting with PDF documents,
complete with session state caching, grounded LLM responses, and verifiable citations.
"""

import hashlib
import uuid
from typing import Dict, List, Optional
import streamlit as st

import backend
from settings import PROVIDER_SPECS, SETTINGS, resolve_provider_config
from ui_helpers import (
    build_llm_history,
    compute_doc_stats,
    format_citation_chips,
    format_citation_html,
    get_session_collections_dir,
    list_sample_pdfs,
    render_pdf_page_preview,
)
from backend import (
    PDFProcessor,
    TextChunker,
    EmbeddingManager,
    FAISSVectorStore,
    LLMClient,
    PDFExtractionError,
    RAGError
)

# Page configuration
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for cards and badges
st.markdown(
    """
    <style>
    .metric-box {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .citation-box {
        border-left: 3px solid #4CAF50;
        padding-left: 10px;
        margin-bottom: 12px;
        font-size: 0.9em;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================================
# Session State Initialization
# ============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "current_file_hash" not in st.session_state:
    st.session_state.current_file_hash = None

if "current_file_name" not in st.session_state:
    st.session_state.current_file_name = None

if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {"chunks": 0, "documents": 0}

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]

if "pdf_bytes_by_doc" not in st.session_state:
    st.session_state.pdf_bytes_by_doc = {}

session_collections_dir = get_session_collections_dir(st.session_state.session_id)


@st.cache_resource(show_spinner=False)
def _warm_embedding_model() -> bool:
    """Warms up the local embedding model once per Streamlit server process."""
    EmbeddingManager.get_dimension()
    return True


def _ingest_pdf_items(items: List[tuple]) -> int:
    """Ingests (filename, file_bytes) pairs into the session vector store."""
    was_empty = st.session_state.vector_store is None or st.session_state.vector_store.index.ntotal == 0
    if st.session_state.vector_store is None:
        st.session_state.vector_store = FAISSVectorStore(dimension=EmbeddingManager.get_dimension())

    store: FAISSVectorStore = st.session_state.vector_store
    newly_indexed = 0
    for filename, file_bytes in items:
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
        st.session_state.pdf_bytes_by_doc[file_hash] = file_bytes
        if store.has_document(file_hash):
            continue

        with st.spinner(f"Ingesting '{filename}'..."):
            try:
                size_mb = len(file_bytes) / (1024 * 1024)
                if size_mb > SETTINGS.max_upload_size_mb:
                    raise PDFExtractionError(
                        f"File is {size_mb:.1f} MB, which exceeds the {SETTINGS.max_upload_size_mb} MB upload limit."
                    )
                pages = PDFProcessor.extract_pages(
                    file_bytes,
                    enable_ocr=not SETTINGS.demo_mode,
                    ocr_dpi=SETTINGS.ocr_dpi,
                )
                chunks = TextChunker.chunk_pages(
                    pages=pages,
                    document_name=filename,
                    document_id=file_hash
                )
                texts = [c.text for c in chunks]
                embeddings = EmbeddingManager.encode_texts(texts)
                if store.index.ntotal == 0 and embeddings.shape[0] > 0:
                    store = FAISSVectorStore(dimension=embeddings.shape[1])
                    st.session_state.vector_store = store
                store.add_chunks(chunks, embeddings)
                newly_indexed += 1
            except PDFExtractionError as pe:
                if SETTINGS.demo_mode and "No extractable text" in str(pe):
                    st.error(
                        f"PDF Extraction Failed ({filename}): No selectable text found. "
                        "OCR is disabled in the public demo, so scanned or image-only PDFs cannot be processed."
                    )
                else:
                    st.error(f"PDF Extraction Failed ({filename}): {str(pe)}")
            except Exception as e:
                st.error(f"Processing Error ({filename}): {str(e)}")

    if newly_indexed > 0:
        st.session_state.current_file_name = ", ".join(
            d["document_name"] for d in store.list_documents()
        )
        st.session_state.doc_stats = compute_doc_stats(store)
        if was_empty:
            st.session_state.messages = []
        st.success(f"Added {newly_indexed} document(s) to collection ({store.index.ntotal} vectors).")
    return newly_indexed


if not st.session_state.get("_model_warmed"):
    with st.spinner("Warming up embedding model..."):
        _warm_embedding_model()
        st.session_state["_model_warmed"] = True


# ============================================================================
# Sidebar Configuration & Document Ingestion
# ============================================================================

with st.sidebar:
    st.title("⚙️ RAG Settings & PDF")
    st.markdown("Upload a document to extract text, build a local FAISS index, and query with grounded AI.")

    # File uploader (supports multi-document collections)
    uploader_label = (
        f"Upload PDF document(s) (max {SETTINGS.max_upload_size_mb} MB each)"
        if SETTINGS.demo_mode
        else "Upload PDF document(s)"
    )
    uploaded_files = st.file_uploader(
        uploader_label,
        type=["pdf"],
        accept_multiple_files=True
    )
    if SETTINGS.demo_mode:
        st.caption(
            "PDF only, max 10 MB per file. Uploads stay isolated in your session and are not saved permanently. "
            "Do not upload private or sensitive documents."
        )

    # Document Ingestion Handler (incrementally adds new files by SHA-256)
    if uploaded_files:
        _ingest_pdf_items([(uf.name, uf.getvalue()) for uf in uploaded_files])

    # Bundled Sample PDFs
    sample_pdfs = list_sample_pdfs()
    if SETTINGS.demo_mode:
        sample_pdfs = [item for item in sample_pdfs if item["name"] == "ragas_paper.pdf"] or sample_pdfs[:1]
    if sample_pdfs:
        sample_map = {item["name"]: item["path"] for item in sample_pdfs}
        selected_sample = st.selectbox(
            "Or try a bundled sample PDF",
            options=list(sample_map.keys()),
            index=0,
        )
        if st.button("Try a sample PDF", use_container_width=True):
            with open(sample_map[selected_sample], "rb") as sf:
                _ingest_pdf_items([(selected_sample, sf.read())])

    # Persistent Collection Save / Load (isolated per session; disabled in DEMO_MODE)
    if not SETTINGS.demo_mode:
        st.markdown("### 💾 Persistent Collections")
        collection_name = st.text_input("Collection Name", value="default", help="Saved in your session collection folder")
        col_save, col_load = st.columns(2)
        with col_save:
            if st.button("Save", use_container_width=True, disabled=st.session_state.vector_store is None or st.session_state.vector_store.index.ntotal == 0):
                try:
                    backend.save_collection(st.session_state.vector_store, collection_name, base_dir=session_collections_dir)
                    st.success(f"Saved '{collection_name}'")
                except Exception as e:
                    st.error(f"Save failed: {e}")
        with col_load:
            available_cols = backend.list_collections(base_dir=session_collections_dir)
            if st.button("Load", use_container_width=True, disabled=not available_cols):
                try:
                    target_col = collection_name if collection_name in available_cols else available_cols[0]
                    loaded = backend.load_collection(target_col, base_dir=session_collections_dir)
                    st.session_state.vector_store = loaded
                    st.session_state.current_file_name = ", ".join(
                        d["document_name"] for d in loaded.list_documents()
                    )
                    st.session_state.doc_stats = compute_doc_stats(loaded)
                    st.session_state.messages = []
                    st.success(f"Loaded '{target_col}' ({loaded.index.ntotal} vectors)")
                except Exception as e:
                    st.error(f"Load failed: {e}")

    # Document Info & Metadata Filter Display
    selected_doc_ids = None
    if st.session_state.vector_store is not None and st.session_state.vector_store.index.ntotal > 0:
        docs_meta = st.session_state.vector_store.list_documents()
        st.markdown("### 📄 Active Collection")
        st.markdown(
            f"""
            - **Documents:** `{len(docs_meta)}`
            - **Chunks / Vectors:** `{st.session_state.vector_store.index.ntotal}`
            """
        )
        if len(docs_meta) > 1:
            doc_label_map = {
                f"{d['document_name']} ({d['chunk_count']} chunks)": d["document_id"]
                for d in docs_meta
            }
            selected_labels = st.multiselect(
                "Filter by Document(s)",
                options=list(doc_label_map.keys()),
                default=list(doc_label_map.keys()),
                help="Restrict retrieval to specific documents in the collection"
            )
            if selected_labels and len(selected_labels) < len(doc_label_map):
                selected_doc_ids = [doc_label_map[lbl] for lbl in selected_labels]

    st.divider()

    # Retrieval Tuning Parameters
    st.markdown("### 🔍 Retrieval Parameters")
    top_k = st.slider("Top-K Passages", min_value=1, max_value=8, value=SETTINGS.top_k, help="Number of context passages retrieved")
    score_threshold = st.slider(
        "Min Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=SETTINGS.similarity_threshold,
        step=0.05,
        help="Cosine similarity score cutoff (-1.0 to 1.0)"
    )
    if SETTINGS.demo_mode:
        enable_rerank = st.checkbox(
            "Cross-Encoder Reranking (Optional)",
            value=False,
            help="Off by default in the public demo. Opt in to re-score retrieved candidates with ms-marco-MiniLM-L-6-v2 (higher precision, slower on CPU, extra memory)."
        )
        st.caption("ℹ️ Cross-encoder reranking is optional and off by default to keep demo latency and memory low.")
    else:
        enable_rerank = st.checkbox(
            "Cross-Encoder Reranking",
            value=SETTINGS.rerank,
            help="Re-score retrieved candidates with ms-marco-MiniLM-L-6-v2 for higher precision"
        )
    _mode_captions = {
        "hybrid": "⚡ **Hybrid Search Active:** Dense FAISS + Sparse BM25 + Acronym Resolution",
        "rrf": "⚡ **RRF Search Active:** Reciprocal Rank Fusion (Dense FAISS + Sparse BM25)",
        "dense": "⚡ **Dense Search Active:** Cosine Similarity (FAISS)",
        "bm25": "⚡ **BM25 Search Active:** Sparse Lexical Matching",
    }
    st.caption(_mode_captions.get(SETTINGS.retrieval_mode, f"⚡ **Retrieval Mode:** `{SETTINGS.retrieval_mode}`"))

    st.divider()

    # LLM Provider Configuration
    st.markdown("### 🤖 AI Model & Provider")
    if SETTINGS.demo_mode:
        provider = st.selectbox(
            "AI Engine",
            options=[
                "Built-in (Free / No Key Required)",
                "Groq",
                "Gemini",
                "NVIDIA NIM",
                "OpenRouter",
                "OpenAI (Cloud)",
            ],
            index=0,
            help="Defaults to the free built-in extractive engine. Optionally bring your own API key (kept in your session only)."
        )
    else:
        provider = st.selectbox(
            "AI Engine",
            options=[
                "Built-in (Free / No Key Required)",
                "Auto (.env)",
                "Groq",
                "Gemini",
                "NVIDIA NIM",
                "OpenRouter",
                "OpenAI (Cloud)",
                "Local (Ollama / LM Studio)",
                "Custom Endpoint"
            ],
            index=0,
            help="Choose between the built-in free document engine, .env auto-detected provider, cloud APIs, or local models"
        )

    env_api_key = "" if SETTINGS.demo_mode else (SETTINGS.openai_api_key or "")
    env_base_url = "" if SETTINGS.demo_mode else (SETTINGS.openai_base_url or "")

    active_base_url = None
    active_api_key = None
    active_provider: Optional[str] = None
    active_headers: Optional[Dict[str, str]] = None
    selected_model = "builtin-extractive-synthesizer"

    if provider == "Built-in (Free / No Key Required)":
        selected_model = "builtin-extractive-synthesizer"
        st.caption("🟢 Built-in semantic document engine active (100% free, zero setup required)")

    elif provider == "Auto (.env)":
        resolved = resolve_provider_config("llm")
        if resolved is not None and resolved.is_configured:
            active_provider = resolved.provider
            active_api_key = resolved.api_key
            active_base_url = resolved.base_url
            selected_model = resolved.model
            active_headers = resolved.default_headers or None
            st.caption(f"🟢 Auto-detected `{active_provider}` (`{selected_model}`)")
        else:
            st.caption("🟡 No API key found in `.env`; falling back to Built-in engine")

    elif provider in ("Groq", "Gemini", "NVIDIA NIM", "OpenRouter"):
        prov_key_map = {
            "Groq": "groq",
            "Gemini": "gemini",
            "NVIDIA NIM": "nvidia",
            "OpenRouter": "openrouter",
        }
        prov_name = prov_key_map[provider]
        spec = PROVIDER_SPECS[prov_name]
        key_help = (
            "Kept in your session only — never written to environment variables, cached, or shared with other visitors."
            if SETTINGS.demo_mode
            else f"Leave blank to use {spec.key_env} from .env"
        )
        key_input = st.text_input(
            f"{provider} API Key",
            value="",
            type="password",
            key=f"api_key_input_{prov_name}",
            help=key_help,
        )
        if SETTINGS.demo_mode:
            active_api_key = key_input.strip() or None
        else:
            resolved = resolve_provider_config("llm")
            env_prov_key = (
                resolved.api_key
                if resolved and resolved.provider == prov_name
                else None
            )
            if not env_prov_key:
                import os as _os
                env_prov_key = _os.getenv(spec.key_env, "").strip() or None
            active_api_key = key_input.strip() or env_prov_key
        active_base_url = spec.base_url
        active_provider = prov_name
        selected_model = st.text_input("Model", value=spec.default_model)
        if active_api_key:
            st.caption(f"🟢 {provider} `{selected_model}` configured (session only)" if SETTINGS.demo_mode else f"🟢 {provider} `{selected_model}` configured")
        else:
            st.caption(f"🟡 Paste your {provider} key or use Built-in engine")

    elif provider == "OpenAI (Cloud)":
        key_help = (
            "Kept in your session only — never written to environment variables, cached, or shared with other visitors."
            if SETTINGS.demo_mode
            else "Leave blank to use OPENAI_API_KEY from environment"
        )
        api_key_input = st.text_input(
            "OpenAI API Key",
            value="",
            type="password",
            key="api_key_input_openai",
            help=key_help,
        )
        active_api_key = api_key_input.strip() or (None if SETTINGS.demo_mode else (env_api_key.strip() or None))
        selected_model = st.selectbox(
            "Model",
            options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
            index=0
        )
        active_base_url = None if SETTINGS.demo_mode else (env_base_url.strip() or None)
        active_provider = "openai"
        if active_api_key:
            st.caption(f"🟢 OpenAI `{selected_model}` active (session only)" if SETTINGS.demo_mode else f"🟢 OpenAI `{selected_model}` active")
        else:
            st.caption("🟡 Paste OpenAI key or use Built-in engine")

    elif provider == "Local (Ollama / LM Studio)":
        local_base = st.text_input(
            "Local Base URL",
            value=env_base_url or "http://localhost:11434/v1",
            help="Ollama is http://localhost:11434/v1, LM Studio is http://localhost:1234/v1"
        )
        selected_model = st.text_input(
            "Model Name",
            value="llama3.2",
            help="Ensure this model is installed locally (e.g. ollama run llama3.2)"
        )
        active_base_url = local_base.strip()
        active_api_key = "local-key-not-required"
        active_provider = "local"
        st.caption(f"🟢 Local endpoint: `{selected_model}`")

    elif provider == "Custom Endpoint":
        custom_base = st.text_input(
            "Base URL",
            value=env_base_url or "https://api.groq.com/openai/v1"
        )
        custom_key = st.text_input("API Key", type="password")
        selected_model = st.text_input("Model Identifier", value=PROVIDER_SPECS["groq"].default_model)
        active_base_url = custom_base.strip()
        active_api_key = custom_key.strip() or env_api_key.strip() or None
        active_provider = "custom"

    st.divider()

    # Chat Actions
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def _render_assistant_extras(
    msg_idx: int,
    sources: List[dict],
    rewritten_query: Optional[str] = None,
    model_used: Optional[str] = None,
    retrieval_mode: Optional[str] = None,
    abstention_reason: Optional[str] = None,
) -> None:
    """Renders metadata badges, abstention reason, citations, and optional PDF page previews."""
    meta_parts: List[str] = []
    if retrieval_mode:
        meta_parts.append(f"Mode: `{retrieval_mode}`")
    if model_used:
        meta_parts.append(f"Model: `{model_used}`")
    if rewritten_query:
        meta_parts.append(f"Search query: `{rewritten_query}`")
    if meta_parts:
        st.caption(" | ".join(meta_parts))
    if abstention_reason:
        st.caption(f"🛡️ Abstention gate: {abstention_reason}")

    if sources:
        with st.expander(f"📚 View {len(sources)} Source Citations"):
            for idx, src in enumerate(sources, 1):
                chunk = src["chunk"]
                st.markdown(
                    format_citation_html(
                        idx=idx,
                        page_number=chunk["page_number"],
                        score=src["score"],
                        chunk_id=chunk["chunk_id"],
                        text=chunk["text"],
                    ),
                    unsafe_allow_html=True,
                )
                doc_bytes = st.session_state.pdf_bytes_by_doc.get(chunk.get("document_id"))
                if doc_bytes:
                    if st.checkbox(
                        f"Preview Page {chunk['page_number']} (Citation #{idx})",
                        key=f"preview_{msg_idx}_{idx}_{chunk['chunk_id']}",
                    ):
                        png_bytes, highlighted = render_pdf_page_preview(
                            pdf_bytes=doc_bytes,
                            page_number=chunk["page_number"],
                            snippet=chunk.get("text"),
                        )
                        caption = (
                            f"Page {chunk['page_number']} (matched snippet highlighted)"
                            if highlighted
                            else f"Page {chunk['page_number']}"
                        )
                        st.image(png_bytes, caption=caption, use_container_width=True)


# ============================================================================
# Main Chat Interface
# ============================================================================

st.title("📄💬 Chat with Your PDF")
st.markdown("Ask precise questions and receive answers grounded strictly in your document's text with page citations.")

if SETTINGS.demo_mode:
    st.info(
        "**Public Demo Mode:** Defaults to **built-in extractive answers** (no server API key required). "
        "Optionally select a provider in the sidebar to **bring your own API key** (kept in your session only — never saved or shared). "
        "Cross-encoder reranking is **optional and off by default**; OCR is disabled. "
        "Uploads are isolated per session, capped at 10 MB, and never saved permanently — please do not upload private documents."
    )

# Active Document Warning / Banner
if st.session_state.vector_store is None:
    st.info("👈 **Upload a PDF or try a bundled sample PDF in the sidebar** to start asking questions.")
else:
    st.caption(f"Active Document: **{st.session_state.current_file_name}** | Chunks: **{st.session_state.doc_stats.get('chunks', 0)}**")

# Example questions in DEMO_MODE when sample PDF is loaded
pending_example_q: Optional[str] = None
if SETTINGS.demo_mode and st.session_state.vector_store is not None:
    st.markdown("**Try an example question:**")
    ex_cols = st.columns(3)
    example_questions = [
        "How is answer relevance computed using cosine similarity?",
        "What is WikiEval?",
        "What was Apple Q4 2024 iPhone revenue?",
    ]
    for col, eq in zip(ex_cols, example_questions):
        if col.button(eq, use_container_width=True):
            pending_example_q = eq

# Render Conversation History
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        display_text = (
            format_citation_chips(msg["content"])
            if msg["role"] == "assistant"
            else msg["content"]
        )
        st.markdown(display_text)
        if msg["role"] == "assistant":
            _render_assistant_extras(
                msg_idx=msg_idx,
                sources=msg.get("sources", []),
                rewritten_query=msg.get("rewritten_query"),
                model_used=msg.get("model_used"),
                retrieval_mode=msg.get("retrieval_mode"),
                abstention_reason=msg.get("abstention_reason"),
            )

# Chat Input & Response Generation
chat_prompt = st.chat_input(
    "Ask anything about your document...",
    disabled=(st.session_state.vector_store is None)
)
user_input = pending_example_q or chat_prompt

if user_input:
    # Append user question
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Initialize LLM client
    llm_client = LLMClient(
        api_key=active_api_key,
        model=selected_model,
        base_url=active_base_url,
        provider=active_provider,
        default_headers=active_headers,
    )
    retrieval_label = f"{SETTINGS.retrieval_mode} + rerank" if enable_rerank else SETTINGS.retrieval_mode

    # Generate answer
    with st.chat_message("assistant"):
        stream_placeholder = st.empty()
        streamed_chunks: List[str] = []

        def _on_token(tok: str) -> None:
            streamed_chunks.append(tok)
            stream_placeholder.markdown("".join(streamed_chunks) + "▌")

        with st.spinner("Searching document passages and synthesizing answer..."):
            try:
                llm_history = build_llm_history(st.session_state.messages, current_question=user_input)
                rag_response = backend.query_pdf(
                    question=user_input,
                    vector_store=st.session_state.vector_store,
                    top_k=top_k,
                    score_threshold=score_threshold,
                    llm_client=llm_client,
                    chat_history=llm_history,
                    mode=SETTINGS.retrieval_mode,
                    rerank=enable_rerank,
                    filter_document_ids=selected_doc_ids,
                    on_token=_on_token if llm_client.is_configured() else None,
                )

                rewritten_display = (
                    rag_response.rewritten_query
                    if rag_response.rewritten_query and rag_response.rewritten_query.strip() != user_input.strip()
                    else None
                )

                stream_placeholder.markdown(format_citation_chips(rag_response.answer))

                # Display citation verification banner if hallucinated citations detected
                if rag_response.citation_validation and rag_response.citation_validation.get("is_valid") is False:
                    hallucinated = rag_response.citation_validation.get("hallucinated_citations", [])
                    st.warning(
                        f"⚠️ **Citation Alert:** The assistant referenced Page(s) {hallucinated}, "
                        "which were not in the retrieved passages. Use caution regarding unverified page claims."
                    )

                # Format source data for session state
                serialized_sources = [
                    {
                        "chunk": res.chunk.to_dict(),
                        "score": res.score
                    }
                    for res in rag_response.sources
                ]

                msg_idx = len(st.session_state.messages)
                _render_assistant_extras(
                    msg_idx=msg_idx,
                    sources=serialized_sources,
                    rewritten_query=rewritten_display,
                    model_used=rag_response.model_used,
                    retrieval_mode=retrieval_label,
                    abstention_reason=rag_response.abstention_reason if rag_response.abstained else None,
                )

                # Append assistant response to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": rag_response.answer,
                    "sources": serialized_sources,
                    "rewritten_query": rewritten_display,
                    "model_used": rag_response.model_used,
                    "retrieval_mode": retrieval_label,
                    "abstention_reason": rag_response.abstention_reason if rag_response.abstained else None,
                })

            except RAGError as re:
                error_msg = f"RAG Pipeline Error: {str(re)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg, "sources": []})
            except Exception as e:
                error_msg = f"An unexpected error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg, "sources": []})
