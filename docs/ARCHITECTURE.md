# Architecture & Engineering Design

## 1. Module Boundaries

| Module | Responsibility | Key Interfaces |
|---|---|---|
| [`settings.py`](../settings.py) | Loads frozen retrieval/gate config ([`config/frozen.json`](../config/frozen.json)) and `.env` multi-provider credentials (`groq`, `gemini`, `nvidia`, `openrouter`, `openai`) | `PROVIDER_SPECS`, `resolve_provider_config()`, `SETTINGS` |
| [`backend.py`](../backend.py) | Core RAG pipeline: PyMuPDF + RapidOCR extraction, boundary-aware chunking, FAISS + BM25 hybrid retrieval, optional cross-encoder reranking, answerability gate, XML sanitization, citation verification, and LLM / extractive synthesis | `PDFProcessor`, `TextChunker`, `EmbeddingManager`, `FAISSVectorStore`, `LLMClient`, `BuiltinSynthesizer`, `query_pdf()` |
| [`ui_helpers.py`](../ui_helpers.py) | Pure, unit-tested UI helpers separated from Streamlit state: history truncation, HTML escaping, citation chip formatting, sample PDF discovery, and PyMuPDF page preview + snippet highlighting | `build_llm_history()`, `format_citation_html()`, `format_citation_chips()`, `render_pdf_page_preview()` |
| [`frontend.py`](../frontend.py) | Streamlit chat interface, per-session collection isolation, one-click sample PDF ingestion, multi-provider sidebar, token streaming (`on_token`), and expandable page previews | `_ingest_pdf_items()`, `_render_assistant_extras()`, `_warm_embedding_model()` |
| [`eval/`](../eval/PROTOCOL.md) | Reproducible offline + live evaluation suite: corpus fetcher, 100-question dev/test split, paired bootstrap CIs, LLM-as-judge (`eval_generation.py`), human label scorer, and 12-payload prompt-injection harness | `run_eval.py`, `eval_generation.py`, `prompt_injection.py`, `metrics.py` |

---

## 2. Persistence & Security Design

1. **Native Vector Persistence (No `pickle`)**:
   - `FAISSVectorStore.save()` / `load()` persist `faiss_store.index` via native `faiss.write_index()` / `faiss.read_index()` and chunk metadata via `faiss_store_meta.json` (`{base_name}_meta.json`, storing `chunks`, `chunk_size`, and `chunk_overlap`), eliminating arbitrary-code-execution risks from `pickle` deserialization.
2. **Path-Traversal Isolation**:
   - `_resolve_safe_subdir(base_dir, name)` canonicalizes paths and verifies containment under `base_dir`, isolating each browser session's saved collections in `collections/<session_id>/`.
3. **Prompt-Injection & Context-Breakout Hardening**:
   - Untrusted PDF chunk text is wrapped in `<document_context>...</document_context>` with explicit system instructions treating it as passive data.
   - `sanitize_document_context()` escapes `<document_context>`, `</document_context>`, `<system>`, and `</system>` tags (case-insensitive, with optional whitespace) as `&lt;...&gt;` before prompt assembly to block XML-breakout payloads (`INJ-05`).
4. **Unicode Citation Normalization & Page Verification**:
   - `normalize_citation_brackets()` normalizes Unicode lenticular brackets (`【Page 47】` with `\u202f` / `\u00a0` spaces emitted by models such as `openai/gpt-oss-20b`) before `verify_citations()` cross-checks cited pages against retrieved chunks.
5. **Calibrated Answerability Gate (`0.65`)**:
   - `query_pdf()` checks the top hybrid retrieval score against `answerability_threshold = 0.65` from [`config/frozen.json`](../config/frozen.json) (`0.8081` dev AUROC, `0.795` test AUROC; refined from the initial `dev_results.json` grid-search selection of `[0.35, 0.50, 0.15]` / `0.703` / `0.807` prior to the test run) and abstains with an explicit `abstention_reason` when confidence is below threshold.
6. **UI XSS Prevention**:
   - `format_citation_html()` escapes all document-derived `chunk_id` and `text` strings via `html.escape(..., quote=True)` before rendering HTML citation cards.

---

## 3. Key Engineering Trade-offs

| Decision | Chosen Default | Alternative Considered | Rationale & Measured Evidence |
|---|---|---|---|
| **First-stage retrieval** | `hybrid` (`0.45` dense + `0.40` BM25 + `0.15` overlap), `rerank=false` | `hybrid+rerank` (`ms-marco-MiniLM-L-6-v2`) or pure `dense` | On held-out test (`n=38`), `hybrid` beats `dense` by `+0.132` Recall@5 (`0.605` vs `0.474`, `p = 0.0036`) at `26.6 ms` p50. `hybrid+rerank` improves MRR by `+0.056` (`p = 0.0260`) but costs `2,565.5 ms` p50 (~100× slower on CPU), so reranking is exposed as an opt-in sidebar toggle. |
| **Chunking** | `1200` chars / `225` overlap | `400` / `75` or `800` / `150` | Tuned on `dev` (`eval/tuning_log.csv`); `1200/225` improved multi-chunk and table-lookup recall (`1.000` R@5 on `table_number_lookup`) while keeping passages focused for `top_k=4` synthesis. |
| **Zero-key fallback vs. LLM** | `BuiltinSynthesizer` default + multi-provider `LLMClient` | Mandatory OpenAI key | Allows instant local/CI/Docker execution without API secrets (`0.0%` prompt-injection ASR, `402.7 ms` p50), while cloud LLMs (`groq` `openai/gpt-oss-20b`) raise judge correctness from `0.340` to `0.680` and faithfulness from `0.540` to `1.000`. |
| **OCR fallback** | `RapidOCR` at `130` DPI | Higher DPI (`200+`) or heavy vision models | Keeps CPU ingestion lightweight and offline, at the cost of `0.200` R@5 on `scanned_ocr_test` due to word-fusion artifacts (documented in [`eval/ERRORS.md`](../eval/ERRORS.md)). |
