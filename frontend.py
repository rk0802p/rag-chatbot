"""
Streamlit Web Interface for RAG Chatbot.

Provides a robust, multi-turn conversational UI for chatting with PDF documents,
complete with session state caching, grounded LLM responses, and verifiable citations.
"""

import hashlib
import uuid
import streamlit as st

import backend
from settings import SETTINGS
from ui_helpers import (
    build_llm_history,
    compute_doc_stats,
    format_citation_html,
    get_session_collections_dir,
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

session_collections_dir = get_session_collections_dir(st.session_state.session_id)


# ============================================================================
# Sidebar Configuration & Document Ingestion
# ============================================================================

with st.sidebar:
    st.title("⚙️ RAG Settings & PDF")
    st.markdown("Upload a document to extract text, build a local FAISS index, and query with grounded AI.")

    # File uploader (supports multi-document collections)
    uploaded_files = st.file_uploader(
        "Upload PDF document(s)",
        type=["pdf"],
        accept_multiple_files=True
    )

    # Document Ingestion Handler (incrementally adds new files by SHA-256)
    if uploaded_files:
        was_empty = st.session_state.vector_store is None or st.session_state.vector_store.index.ntotal == 0
        if st.session_state.vector_store is None:
            st.session_state.vector_store = FAISSVectorStore(dimension=EmbeddingManager.get_dimension())

        store: FAISSVectorStore = st.session_state.vector_store
        newly_indexed = 0
        for uf in uploaded_files:
            file_bytes = uf.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
            if store.has_document(file_hash):
                continue

            with st.spinner(f"Ingesting '{uf.name}'..."):
                try:
                    pages = PDFProcessor.extract_pages(file_bytes)
                    chunks = TextChunker.chunk_pages(
                        pages=pages,
                        document_name=uf.name,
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
                    st.error(f"PDF Extraction Failed ({uf.name}): {str(pe)}")
                except Exception as e:
                    st.error(f"Processing Error ({uf.name}): {str(e)}")

        if newly_indexed > 0:
            st.session_state.current_file_name = ", ".join(
                d["document_name"] for d in store.list_documents()
            )
            st.session_state.doc_stats = compute_doc_stats(store)
            if was_empty:
                st.session_state.messages = []
            st.success(f"Added {newly_indexed} document(s) to collection ({store.index.ntotal} vectors).")

    # Persistent Collection Save / Load (isolated per session)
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
    enable_rerank = st.checkbox(
        "Cross-Encoder Reranking",
        value=False,
        help="Re-score retrieved candidates with ms-marco-MiniLM-L-6-v2 for higher precision"
    )
    st.caption("⚡ **Hybrid Search Active:** Dense FAISS + Sparse BM25 + Acronym Resolution")

    st.divider()

    # LLM Provider Configuration
    st.markdown("### 🤖 AI Model & Provider")
    provider = st.selectbox(
        "AI Engine",
        options=[
            "Built-in (Free / No Key Required)",
            "Groq (Llama 3.3 70B - Free Key)",
            "OpenAI (Cloud)",
            "Local (Ollama / LM Studio)",
            "Custom Endpoint"
        ],
        index=0,
        help="Choose between the built-in free document engine, Groq, OpenAI, or local models"
    )

    env_api_key = SETTINGS.openai_api_key or ""
    env_base_url = SETTINGS.openai_base_url or ""

    active_base_url = None
    active_api_key = None
    selected_model = "builtin"

    if provider == "Built-in (Free / No Key Required)":
        selected_model = "builtin-extractive-synthesizer"
        active_api_key = None
        active_base_url = None
        st.caption("🟢 Built-in semantic document engine active (100% free, zero setup required)")

    elif provider == "Groq (Llama 3.3 70B - Free Key)":
        groq_key = st.text_input(
            "Groq API Key (Free at console.groq.com)",
            value="",
            type="password",
            help="Free API key from console.groq.com (no credit card required)"
        )
        active_api_key = groq_key.strip() or env_api_key.strip() or None
        active_base_url = "https://api.groq.com/openai/v1"
        selected_model = "llama-3.3-70b-versatile"
        if active_api_key:
            st.caption("🟢 Groq Llama 3.3 70B configured")
        else:
            st.caption("🟡 Paste your free Groq key or use Built-in engine")

    elif provider == "OpenAI (Cloud)":
        api_key_input = st.text_input(
            "OpenAI API Key",
            value="",
            type="password",
            help="Leave blank to use OPENAI_API_KEY from environment"
        )
        active_api_key = api_key_input.strip() or env_api_key.strip() or None
        selected_model = st.selectbox(
            "Model",
            options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
            index=0
        )
        active_base_url = env_base_url.strip() or None
        if active_api_key:
            st.caption(f"🟢 OpenAI `{selected_model}` active")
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
        st.caption(f"🟢 Local endpoint: `{selected_model}`")

    elif provider == "Custom Endpoint":
        custom_base = st.text_input(
            "Base URL",
            value=env_base_url or "https://api.groq.com/openai/v1"
        )
        custom_key = st.text_input("API Key", type="password")
        selected_model = st.text_input("Model Identifier", value="llama-3.3-70b-versatile")
        active_base_url = custom_base.strip()
        active_api_key = custom_key.strip() or env_api_key.strip() or None

    st.divider()

    # Chat Actions
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================================================
# Main Chat Interface
# ============================================================================

st.title("📄💬 Chat with Your PDF")
st.markdown("Ask precise questions and receive answers grounded strictly in your document's text with page citations.")

# Active Document Warning / Banner
if st.session_state.vector_store is None:
    st.info("👈 **Upload a PDF in the sidebar** to start asking questions.")
else:
    st.caption(f"Active Document: **{st.session_state.current_file_name}** | Chunks: **{st.session_state.doc_stats.get('chunks', 0)}**")

# Render Conversation History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Display expandable source citations for assistant messages
        if msg.get("rewritten_query"):
            st.caption(f"🔍 Search query: `{msg['rewritten_query']}`")
        sources = msg.get("sources", [])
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

# Chat Input & Response Generation
user_input = st.chat_input(
    "Ask anything about your document...",
    disabled=(st.session_state.vector_store is None)
)

if user_input:
    # Append user question
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Initialize LLM client
    llm_client = LLMClient(
        api_key=active_api_key,
        model=selected_model,
        base_url=active_base_url
    )

    # Generate answer
    with st.chat_message("assistant"):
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
                    rerank=enable_rerank,
                    filter_document_ids=selected_doc_ids
                )

                rewritten_display = (
                    rag_response.rewritten_query
                    if rag_response.rewritten_query and rag_response.rewritten_query.strip() != user_input.strip()
                    else None
                )
                if rewritten_display:
                    st.caption(f"🔍 Search query: `{rewritten_display}`")

                st.markdown(rag_response.answer)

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

                # Render sources
                if serialized_sources:
                    with st.expander(f"📚 View {len(serialized_sources)} Source Citations"):
                        for idx, src in enumerate(serialized_sources, 1):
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

                # Append assistant response to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": rag_response.answer,
                    "sources": serialized_sources,
                    "rewritten_query": rewritten_display,
                })

            except RAGError as re:
                error_msg = f"RAG Pipeline Error: {str(re)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg, "sources": []})
            except Exception as e:
                error_msg = f"An unexpected error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg, "sources": []})
