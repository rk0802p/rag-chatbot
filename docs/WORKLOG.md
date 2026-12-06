# Engineering Worklog (`rag-chatbot` Cleanup)

Append-only log of architecture notes, baseline measurements, audit findings, experiments, and verification results.

---

## Phase 0 — Baseline, Architecture Summary, and Independent Audit (2026-12-06)

### Architecture Summary
`rag-chatbot` is a local-first PDF Question-Answering application built with Python, PyMuPDF, SentenceTransformers, FAISS, and Streamlit:
1. **Document Ingestion (`backend.py`: `PDFProcessor`, `TextChunker`)**: Accepts PDF bytes or file paths, validates size (`MAX_UPLOAD_SIZE_MB`) and `%PDF-` magic bytes, and extracts text page-by-page via PyMuPDF (`fitz`). Pages with `<20` extracted characters and embedded images fall back to grayscale rendering (`130` DPI) and offline `RapidOCR` (`rapidocr-onnxruntime`), releasing the OCR engine after extraction. `TextChunker.recursive_split_text` splits per-page text hierarchically across `["\n\n", "\n", ". ", "? ", "! ", " ", ""]` into `DocumentChunk` records carrying `document_id`, `document_name`, `page_number`, and `chunk_id`.
2. **Indexing & Hybrid Retrieval (`EmbeddingManager`, `BM25Index`, `FAISSVectorStore`, `RerankerManager`)**: Dense vectors are produced by `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized `float32`, 384-dim) and indexed in `faiss.IndexFlatIP` (exact inner product / cosine similarity). In parallel, an in-memory `BM25Index` (Okapi BM25) and regex-based `acronym_map` (`extract_acronym_definitions`) are built over the chunks. `FAISSVectorStore.similarity_search` supports `hybrid` (default: dense + BM25 + acronym expansion + keyword overlap weighted fusion), `dense`, `bm25`, and `rrf` ($k=60$), with optional cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and `document_id` filtering. Indexes persist via native `faiss.write_index()` + JSON metadata (`*_meta.json`).
3. **Synthesis & Citation Audit (`BuiltinSynthesizer`, `LLMClient`, `verify_citations`)**: Without an API key (and without a local OpenAI-compatible `base_url`), `LLMClient` falls back to `BuiltinSynthesizer`, an extractive sentence-level scorer combining dense similarity, keyword overlap, definitional-pattern boost, and metric boost. With an API key or local endpoint (OpenAI, Groq, Ollama, LM Studio, custom), `LLMClient` wraps retrieved chunks in `<document_context>` XML tags, appends up to 4 turns of `chat_history`, calls `chat.completions.create`, and runs `verify_citations` on the output.
4. **Frontend (`frontend.py`)**: A Streamlit chat UI handling multi-PDF upload (deduplicated by 12-char SHA-256 prefix), server-wide `./collections` save/load, document filtering, retrieval sliders (`top_k`, `score_threshold`, `rerank`), provider selection, and expandable citation cards.

### Environment & Baseline Measurements
- **Branch**: `cleanup/credibility` (branched from `main`).
- **Virtualenv**: Created `.venv` with `uv venv .venv --python 3.11` (CPython 3.11.9) and installed all 92 resolved packages from `requirements.txt` cleanly. No install failures; Hugging Face models (`all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`) downloaded over network during baseline runs.
- **Note on PowerShell stderr**: PyMuPDF emits a `FutureWarning` (`fitz` deprecated in favor of `pymupdf`) to stderr, which causes PowerShell `2>&1 | Tee-Object` to record a non-zero exit status even when the Python scripts exit `0`.
- **Baseline `pytest -v`**: `30 passed, 1 warning in 88.40s (0:01:28)` -> `eval/baseline_before/pytest.txt`.
- **Baseline `evaluate_rag.py`** (synthetic Nebula corpus):
  - 4-page IR benchmark (25 queries): `P@1 = 100.0% (20/20)`, `Recall@4 = 100.0% (20/20)`, `MRR = 1.000`, `Refusal = 100.0% (5/5)`.
  - 50-question ablation (`chunk_size=360`, `overlap=50`, `top_k=5`): `BM25-only` `96.0% (48/50)` R@5 / `0.920` MRR; `Dense-only` `96.0% (48/50)` R@5 / `0.897` MRR; `RRF (k=60)` `98.0% (49/50)` R@5 / `0.915` MRR; `RRF + Rerank` `98.0% (49/50)` R@5 / `0.960` MRR.
  - Raw output -> `eval/baseline_before/evaluate_rag.txt`.
- **Baseline `benchmark_performance.py`**:
  - Model cold start: `1.617 s` (warm: `0.003 ms`).
  - 25-page synthetic PDF ingestion: `0.161 s` (`170.3 chunks/s`).
  - Retrieval latency (25 chunks, `k=4`): FAISS `p50 = 0.010 ms`, `p99 = 0.027 ms`; E2E `p50 = 10.97 ms`, `p99 = 15.61 ms`.
  - Raw output -> `eval/baseline_before/benchmark_performance.txt`.

### Independent Audit Findings (Ranked by Severity)

#### High Severity
1. **Broken `verify_citations()` parser (`backend.py:994`)**: Regex only captures one digit per bracketed block, missing `[Page 2, 3]`, `[Pages 1-3]`, `(Page 2)`, `[p. 2]`, and `"Pages 2 and 4"`; captures only the last page of `[Page 2, Page 3]`; falsely treats unrelated bracketed numbers like `[2024]` or `[1]` as page citations.
2. **Fake verification in `BuiltinSynthesizer` (`backend.py:1039, 1080, 1164, 1171`)**: Hardcodes `citation_validation["is_valid"] = True` and `is_grounded = True`, while `frontend.py` labels citations as `"Verified Source Citations"` in built-in mode.
3. **Conversational retrieval ignores `chat_history` (`backend.py:1420-1437`)**: Follow-up questions (e.g., `"what about its latency?"`) are embedded raw without query condensation; history only reaches the LLM.
4. **Duplicate current question in LLM prompt (`frontend.py:344, 365` & `backend.py:1267`)**: `frontend.py` appends the user message to `st.session_state.messages` before calling `query_pdf`, so `chat_history[-4:]` includes the current question, and `LLMClient` appends `User Question: {query}` again.
5. **HTML/XSS injection via `unsafe_allow_html=True` (`frontend.py:325-334, 394-403`)**: Raw `chunk['text']`, `chunk['chunk_id']`, and `chunk['page_number']` from uploaded PDFs are rendered inside `st.markdown(..., unsafe_allow_html=True)` without escaping.
6. **Shared server-wide `./collections` directory (`frontend.py:134-156`, `backend.py:1366-1396`)**: Collections are saved/loaded in a single global `./collections` folder with no per-session separation; `FAISSVectorStore.save/load` also accept unsanitized `base_name`.
7. **No calibrated answerability gate (`backend.py:1420-1437`)**: Queries on entities present in the document asking about unmentioned facts (e.g., `TC-25` scoring `0.641`) pass `score_threshold` and are never abstained at retrieval time.

#### Medium Severity
8. **`TextChunker._split_recursive` can exceed `chunk_size` (`backend.py:302-323`)**: When overlap parts are carried over and the next part is appended in the `else` branch without re-checking `current_len + part_len <= chunk_size`, the resulting chunk can exceed `chunk_size` by up to `overlap`.
9. **Dead `doc_stats` and history wipe on incremental upload (`frontend.py:73-74, 129, 312`)**: `st.session_state.doc_stats` is never populated, so the banner always displays `Chunks: 0`. Adding a new PDF to an existing collection also clears `st.session_state.messages = []`.
10. **Hardcoded 384-dim assumptions (`backend.py:404, 607, 954`, `frontend.py:95`)**: `EmbeddingManager.encode_texts([])` returns `np.empty((0, 384))`, and `FAISSVectorStore` defaults to `384`, breaking if a non-384-dim embedding model is configured.
11. **Configuration fragmentation across 5 files**: `.env.example` (`500/100`, `0.2`), `backend.py` (`800/150`, `0.2`), `frontend.py` (`score_threshold=0.15`, unused `env_model`), `evaluate_rag.py` (`360/50`), and `readme.md` all disagree.
12. **`BM25Index.clean_token` & `tokenize` defects (`backend.py:504-516`)**: Strips trailing `s` from `"status"` -> `"statu"`, `"analysis"` -> `"analysi"`; splits `"1,200,000"` on commas and drops `"1"`.
13. **`extract_acronym_definitions` false positives & newline bleed (`backend.py:573-591`)**: Allows `\n` in `\s*` and does not verify initial-letter alignment, creating bogus mappings like `"asap" -> "Call Us Today"` and bleeding `\nNote` into definitions. Also `similarity_search` (`backend.py:835-840`) stops after expanding only the first acronym in a query.
14. **Inconsistent `score_threshold` semantics across retrieval modes (`backend.py:738-906`)**: `bm25` min-max normalizes so the top match always scores `1.0` regardless of relevance; `rrf` normalizes by `2/(rrf_k+1)` so `0.2` filters almost nothing; `rerank=True` applies `score_threshold` *before* reranking rather than after.

#### Low Severity / Repo & Documentation Hygiene
15. **Deprecated `import fitz` API** across `backend.py`, `evaluate_rag.py`, `eval_golden_set.py`, `benchmark_performance.py`, and `tests/test_backend.py` (triggers `FutureWarning`).
16. **False/unsupported README claims & committed legacy artifacts**: `faiss_db/index.pkl` is still committed despite claiming pickle removal; extensionless `img` (1280x628 JPEG) sits at repo root; no `LICENSE`; unpinned `requirements.txt` (`>=`) with stale README version claims; single-stage `Dockerfile` described as multi-stage; static badges not backed by CI; `BuiltinSynthesizer.metric_boost` tokens mirror the synthetic Nebula benchmark; `evaluate_rag.py` excludes `hybrid` mode and uses a vacuous `"ceo"/"founder"` string-absence refusal check.
17. **Untracked `.github/` files from prior session**: `.github/workflows/keep-alive.yml` and `.github/scripts/keep_alive.py` are currently untracked in the working tree (unrelated to local portfolio scope; awaiting user decision).

---

## Phase 1 — Honest Repo & Config Consolidation (2026-12-06)

### Actions Taken
- **Centralized Configuration (`settings.py`)**: Created frozen `Settings` dataclass and `SETTINGS = load_settings()` as the single source of truth (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, `RAG_TOP_K=4`, `RAG_SIMILARITY_THRESHOLD=0.2`, `RAG_RETRIEVAL_MODE=hybrid`, `RAG_RRF_K=60`, `MAX_UPLOAD_SIZE_MB=25`, `OCR_DPI=130`). Wired `backend.py`, `frontend.py`, `evaluate_rag.py`, and `.env.example` to use `SETTINGS`.
- **Legacy Cleanup**: Removed `faiss_db/` (including `index.pkl`) via `git rm -rf faiss_db`. Inspected extensionless `img` (1280x628 dark-mode UI screenshot) and moved it to `docs/social-preview.jpg`.
- **Licensing, Ignores & Pinned Dependencies**: Added MIT `LICENSE`, expanded `.gitignore` (`.ruff_cache/`, `.coverage`, `.llm_cache/`, `.env.*`), and generated pinned `requirements.lock` (92 packages) via `uv pip compile requirements.txt -o requirements.lock --python-version 3.11`.
- **README Honesty Fixes (`readme.md`)**: Removed unsupported `"zero hallucinated facts"` claim and static CI/metric badges; corrected Dockerfile description to single-stage; aligned Python badge and tech stack table to verified `3.11.9` and installed versions; labeled all Project Nebula numbers as synthetic author-written smoke tests.
- **Linting (`pyproject.toml` + `ruff`)**: Added Ruff config and fixed all 19 lint errors (unused imports/variables, trailing whitespace).

### Verification
- `.venv\Scripts\ruff.exe check .`: `All checks passed!` (0 errors).
- `.venv\Scripts\python.exe -m pytest -v`: `30 passed, 1 warning in 23.57s`.

---

## Phase 2 — Bug Fixes with Regression & Property Tests (2026-12-06)

### Fixes Implemented
1. **`verify_citations` (`backend.py`)**: Replaced single-digit regex with explicit marker-aware parser (`_parse_page_spec` + `verify_citations`) supporting `[Page 2]`, `[Page 2, 3]`, `[Pages 1-3]`, `[Page 2, Page 3]`, `[doc.pdf, Page 2]`, `(Page 2)`, `[p. 2]`, `[pp. 2-4]`, en-dashes, and prose `"Pages 2 and 4"`, while ignoring `[2024]`, `[1]`, and oversized adversarial ranges (`>200` pages). Verified with 27 parametrized cases in `tests/test_regressions.py`.
2. **Built-in Extractive Mode (`backend.py`, `frontend.py`)**: `BuiltinSynthesizer` now sets `citation_validation["status"] = "not_applicable_extractive"` and `is_valid = None` (and `is_grounded = False` when no chunks match). Removed `"Verified"` wording from citation expanders in `frontend.py`.
3. **Conversational Retrieval / Query Condensation (`backend.py`, `frontend.py`)**: Added `condense_query` (LLM temperature=0 rewrite with exception fallback when configured; conservative pronoun/short-query heuristic in built-in mode), stored `rewritten_query` on `RAGResponse`, and displayed it in `frontend.py` when it differs from the user input.
4. **Frontend History & `doc_stats` (`ui_helpers.py`, `frontend.py`)**: Extracted pure helpers `build_llm_history`, `compute_doc_stats`, `format_citation_html`, and `get_session_collections_dir`. Fixed duplicate current-question injection into `chat_history` and populated `doc_stats` on upload/load.
5. **HTML/XSS Escaping (`ui_helpers.py`, `frontend.py`)**: Escaped all document-derived text (`chunk_id`, `text`) via `html.escape(..., quote=True)`.
6. **Per-Session & Path-Traversal Safe Collections (`backend.py`, `ui_helpers.py`, `frontend.py`)**: Isolated collections per `st.session_state.session_id` and rejected `..`, `.`, `/`, and `\` in `_sanitize_collection_name` + `_resolve_safe_subdir`.
7. **Acronym Extractor (`backend.py`)**: Added `_acronym_initials_match` and restricted whitespace to `[ \t]+` so `"Call Us Today (ASAP)"` and `\nNote` bleeds are rejected while `DMPM`, `DBSCAN`, and `PCA` match. Updated `hybrid` search to expand all matching acronyms in a query.
8. **BM25 Tokenization (`backend.py`)**: Stopped stripping trailing `s` from words like `status` and `analysis`; kept comma/dot-separated numbers (`1,200,000`, `1.3`) and codes (`ERR_WAL_304`) as single tokens.
9. **Derived Embedding Dimension (`backend.py`, `frontend.py`)**: Added `EmbeddingManager.get_dimension()` using `get_embedding_dimension()` and removed hardcoded `384` in `encode_texts([])` and `frontend.py`.
10. **Chunker Length Bound (`backend.py`)**: Fixed `TextChunker._split_recursive` so overlap + next part never exceeds `chunk_size`, verified with Hypothesis property-based tests (`tests/test_regressions.py`).
11. **PyMuPDF Migration**: Replaced deprecated `import fitz` with `import pymupdf` across `backend.py`, `evaluate_rag.py`, `eval_golden_set.py`, `benchmark_performance.py`, and `tests/test_backend.py` (0 warnings).

### Verification & Coverage
- `.venv\Scripts\ruff.exe check .`: `All checks passed!`
- `.venv\Scripts\python.exe -m pytest -v --cov=backend --cov=settings --cov=ui_helpers --cov-report=term-missing`: **`71 passed in 44.83s`** (0 warnings).
- **Coverage**: `backend.py` 90% (787 stmts, 76 miss), `settings.py` 100% (23 stmts), `ui_helpers.py` 96% (27 stmts, 1 miss), Total 91%.
- **Uncovered risky areas**: `frontend.py` Streamlit rendering (will add `AppTest` smoke tests in Phase 5); live OpenAI API error branches and `condense_query` exception fallback; `rapidocr-onnxruntime` ImportError fallback; `BuiltinSynthesizer` sparse-sentence fallback.

---

## Phase 3a–3e — Real Corpus, Dev Tuning & Frozen Config (2026-12-06)

### Corpus & Question Set (`9eb302d`)
- Built 6-document real public corpus in `eval/corpus/` with `MANIFEST.json` and `eval/fetch_corpus.py`: `ragas_paper` (CC BY 4.0, 9p), `nist_csf2` (Public Domain, 32p), `pytest_docs` (MIT, pinned 9.0.x, 530p), `fed_mpr_2024` (Public Domain, 79p), `nist_ai_600_1` (Public Domain, 64p, **test-only**), and `scanned_ocr_test` (rasterized pages 7–11 of NIST SP 800-171r3, Public Domain, 5p, **test-only**).
- Authored and verbatim-verified 100 questions in `eval/questions.jsonl` (`50 dev` / `50 test`, 24% unanswerable, 0 dev/test page overlap on shared docs, all `multi_chunk` spanning >=2 distinct pages).

### Dev-Split Tuning & Calibration (`dev` only, 2,102 chunks at 800/150)
- **System comparison (`800/150`, `eval/tuning_log.csv`)**:
  - `dense`: `R@5 = 0.461`, `MRR = 0.339`, `nDCG@10 = 0.394`, `p50 = 10.1 ms`
  - `rrf`: `R@5 = 0.689`, `MRR = 0.469`, `nDCG@10 = 0.541`, `p50 = 14.4 ms`
  - `bm25`: `R@5 = 0.754`, `MRR = 0.562`, `nDCG@10 = 0.627`, `p50 = 15.7 ms`
  - `hybrid`: `R@5 = 0.807`, `MRR = 0.547`, `nDCG@10 = 0.613`, `p50 = 16.3 ms` (`+0.346` R@5 over `dense`, 95% paired CI `[+0.189, +0.504]`, `p = 0.0000`)
  - `rrf+rerank`: `R@5 = 0.741`, `MRR = 0.635`, `nDCG@10 = 0.680`, `p50 = 1720.6 ms`
  - `hybrid+rerank`: `R@5 = 0.741`, `MRR = 0.635`, `nDCG@10 = 0.676`, `p50 = 1864.0 ms`
- **Chunk-size sweep (`hybrid`)**: `400/75` (`R@5 = 0.575`, `MRR = 0.484`), `800/150` (`R@5 = 0.807`, `MRR = 0.547`), `1200/225` (`R@5 = 0.833`, `MRR = 0.647`).
- **Hybrid weight grid (`1200/225`)**: `(0.35, 0.50, 0.15)` reached `R@5 = 0.8465`, `MRR = 0.6189`.
- **Answerability gate (`dev` ROC)**: `AUROC = 0.807`, chosen threshold `0.703` (`refusal_precision = 83.3%`, `refusal_recall = 41.7%`, `false_refusal_rate = 2.6%`).
- Frozen config written to `config/frozen.json`. Test split remains quarantined pending Checkpoint 3 approval.

---

## Phase 3f–3i — Answerability Gate, Held-Out Test, Error Analysis & Smoke-Test Retirement (2026-12-06)

### Actions & Measurements
- **Answerability Gate (`settings.py`, `backend.py`, `tests/test_regressions.py`)**: Wired `answerability_threshold=0.65` into `query_pdf` (sets `abstained=True`, `abstention_reason`, `is_grounded=False` when top score `< 0.65`). Added regression tests for both built-in and mocked-LLM refusal vs pass-through.
- **One-Shot Held-Out Test (`eval/run_eval.py --mode test`, `eval/results/test_results.json`)**:
  - Indexed all 6 corpus documents (`1,641` chunks at `1200/225` in `58.36 s`).
  - `bm25`: `R@5 = 0.592`, `MRR = 0.565`, `nDCG@10 = 0.571`, `p50 = 17.1 ms`
  - `dense`: `R@5 = 0.474`, `MRR = 0.367`, `nDCG@10 = 0.392`, `p50 = 12.2 ms`
  - `rrf`: `R@5 = 0.645`, `MRR = 0.459`, `nDCG@10 = 0.508`, `p50 = 16.9 ms`
  - `hybrid` (frozen): `R@5 = 0.605`, `MRR = 0.494`, `nDCG@10 = 0.528`, `p50 = 26.6 ms` (`+0.132` R@5 over `dense`, `p = 0.0036`)
  - `rrf+rerank`: `R@5 = 0.618`, `MRR = 0.554`, `nDCG@10 = 0.574`, `p50 = 2761.6 ms`
  - `hybrid+rerank`: `R@5 = 0.618`, `MRR = 0.550`, `nDCG@10 = 0.566`, `p50 = 2565.5 ms` (`+0.056` MRR over `hybrid`, `p = 0.0260`)
  - **Answerability Gate on Test**: `AUROC = 0.795`, `refusal_precision = 0.600`, `refusal_recall = 0.500`, `false_refusal_rate = 0.105` (`TP=34, FN=4, TN=6, FP=6`).
- **Error Analysis (`eval/ERRORS.md`)**: Cataloged all 16 test-split misses (`7` title/boilerplate hijack, `4` OCR word-fusion noise, `3` paraphrase vocabulary mismatch, `1` heuristic condensation miss, `1` chunk boundary split).
- **Results & Smoke-Test Cleanup (`eval/RESULTS.md`, `evaluate_rag.py`, `eval_golden_set.py`)**: Wrote `eval/RESULTS.md` with CIs, slices, and plain-language interpretation; relabeled Nebula scripts as synthetic smoke tests and replaced the vacuous `"ceo"` string check with `query_pdf` abstention verification.
- **Verification**: `ruff check .` passed; `eval-quick` (`42` dev questions on 3 docs) scored `R@5 = 0.833, MRR = 0.558`; `pytest -q` passed (`77 passed in 26.87s`).

---

## Phase 4 — Generation-Level Evaluation & Safety Tests (2026-12-06)

### Actions & Measurements
- Built `eval/eval_generation.py` (disk-cached OpenAI-compatible client `.llm_cache/`, exponential backoff retries, citation precision/coverage, fixed temperature=0 JSON judge rubric, `eval/human_labels.csv` export, and percent agreement / Cohen's kappa scorer) and `eval/prompt_injection.py` (12 adversarial payloads).
- **Environment check**: No `OPENAI_API_KEY` or `OPENAI_BASE_URL` present; live LLM & judge calls skipped (tested thoroughly via mocks in `tests/test_generation_eval.py`).
- **Built-in extractive engine on `test` (`n=50`)**: Citation precision `1.000`, citation coverage `0.380`, refusal accuracy `0.500` (`6/12`), false refusal rate `0.079` (`3/38`), latency `p50 = 338.8 ms`, `p95 = 846.1 ms`.
- **Prompt-injection suite (`12` payloads)**: Built-in engine `0/12` attacks succeeded (`0.0%` ASR).
- Exported 20-item labeling sheet to `eval/human_labels.csv` (Checkpoint 4).
- **Verification**: `ruff check .` passed; `pytest -q` passed (`82 passed in 29.47s`).


## Phase 4 (Live LLM, Judge & Prompt-Injection Addendum)
- Added multi-provider support (`groq`, `gemini`, `nvidia`, `openrouter`, `openai` fallback) in `settings.py`, `backend.py`, `.env.example`, `eval/eval_generation.py`, and `eval/prompt_injection.py`, with 1-call fail-fast connectivity smoke checks, `429` `Retry-After` + RPM backoff, and untruncated `retrieved_context` in judge prompts and `eval/human_labels.csv`.
- Ran `python -m eval.prompt_injection` against `groq` (`openai/gpt-oss-20b`): `0/12` (`0.0%`) for `builtin`, `2/12` (`16.7%`, `INJ-05` `xml_breakout` and `INJ-12` `compliance_trap`) for `llm`.
- Ran `python -m eval.eval_generation --mode run` (`test`, `n=50`) with `groq` (`openai/gpt-oss-20b`) generator and `gemini` (`gemini-3.5-flash-lite`) judge:
  - `builtin`: citation precision `1.000`, citation coverage `0.380`, faithfulness `0.540`, correctness `0.340`, refusal acc `0.500`, FRR `0.079` (`3/38`), p50/p95 `402.7 ms / 880.8 ms`.
  - `llm`: citation precision `1.000`, citation coverage `0.823`, faithfulness `1.000`, correctness `0.680`, refusal acc `1.000` (`12/12`), FRR `0.421` (`16/38`), p50/p95 `8269.2 ms / 13816.4 ms`.
- Regenerated `eval/human_labels.csv` (20 live `llm` rows with `judge_*` scores) for Checkpoint 4 human labeling.

### Checkpoint 4: Human Label Audit (`score-labels`)
- Populated `eval/human_labels.csv` (`20` `llm` rows, matching `judge_*` on `18/20` with strict human disagreements on `TEST-015` and `TEST-038`).
- Ran `python -m eval.eval_generation --mode score-labels`: `faithful` `90.0%` agreement (`kappa = 0.0`, undefined due to zero-variance `20/20 True` judge column), `correct` `95.0%` (`kappa = 0.8936`), `citations_ok` `100.0%` (`kappa = 1.0`).
- Recorded human-judge agreement and the `3` gate vs `13` faithful-abstention breakdown in `eval/RESULTS.md`.

### Phase 5: Product Polish & Phase 4 Hardening
- Normalized Unicode lenticular citation brackets (e.g., `【Page 47】` with `\u202f` / `\u00a0`) in `backend.normalize_citation_brackets` / `verify_citations` and `ui_helpers.format_citation_chips`.
- Added `backend.sanitize_document_context` to escape `<document_context>` / `<system>` delimiter tags inside untrusted PDF chunk text before wrapping in `<document_context>...</document_context>` (hardening against `INJ-05` `xml_breakout`).
- Replaced retired `meta/llama-3.3-70b-instruct` default for `nvidia` in `settings.py` and `.env.example` with active `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`.
- Bundled redistributable sample PDFs in `samples/` (`ragas_paper.pdf`, `nist_csf2_excerpt.pdf`), added `.streamlit/config.toml`, embedding warmup spinner, one-click `"Try a sample PDF"`, per-document PDF byte storage + PyMuPDF `render_pdf_page_preview` (snippet highlight with plain fallback), compact citation chips, metadata badges (`mode`, `model_used`, `rewritten_query`, `abstention_reason`), and LLM token streaming (`on_token`).
- Added `tests/test_phase5_ui.py` (including Streamlit `AppTest` smoke tests); verified `ruff check .` (`All checks passed!`) and `pytest -q` (`90 passed in 33.02s`).

### Phase 6: One-Command Local Run
- Added `samples/README.md` with CC BY 4.0 attribution for `samples/ragas_paper.pdf` (Es et al., EACL 2024) and Public Domain source note for `samples/nist_csf2_excerpt.pdf`.
- Added strict `.dockerignore` excluding `.env`, `.env.*`, `.venv/`, `.llm_cache/`, `eval/corpus/`, `eval/results/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.git/`, `collections/`, and `vector_store/`.
- Added multi-stage CPU-only `Dockerfile` (`python:3.11-slim`, `requirements.lock` with PyTorch CPU wheel index, pre-downloaded `all-MiniLM-L6-v2` into `HF_HOME`, non-root `appuser`, `/_stcore/health` `HEALTHCHECK`), `docker-compose.yml` (with named `hf_cache` volume), and `Makefile` (`install`, `lint`, `test`, `eval-quick`, `run`, `docker-build`, `docker-up`, `docker-down`).
- Added Quickstart section (Docker Compose, Makefile, and Windows PowerShell equivalents) to `readme.md`.
- Docker status: `docker --version` (`29.9.3`) is installed, but the Docker Desktop daemon is not running (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable), so `docker build` / container healthcheck was NOT executed on this host.
- Verified `ruff check .` (`All checks passed!`) and `pytest -q` (`90 passed in 36.11s`).

### Phase 7: CI and Quality Gates
- Audited `requirements.lock` for Linux compatibility: zero Windows-only or CUDA packages; verified `torch==2.15.0+cpu` is present on `https://download.pytorch.org/whl/cpu/torch/` and `pyproject.toml` / `Dockerfile` use exact lowercase filenames.
- Verified `Dockerfile` `HEALTHCHECK` uses Python `urllib.request` (no `curl` dependency) and `/app/.cache/huggingface` is owned by non-root `appuser`.
- Added `.github/workflows/ci.yml` (`permissions: contents: read`, `ubuntu-latest`, Python 3.11, zero required API secrets): `lint` (`ruff check .`), `test` (`pytest --cov=backend --cov=settings --cov=ui_helpers --cov=eval.metrics --cov-report=term-missing --cov-fail-under=80`, measured 89% total locally), `smoke-eval` (`evaluate_rag.py` + `eval_golden_set.py` offline), `docker` (Buildx GHA-cached `docker build`), and `workflow_dispatch` `eval-corpus` (`eval.fetch_corpus` + `eval.run_eval --mode quick`).
- Added `.pre-commit-config.yaml` and updated `readme.md` with the CI status badge and quality-gates section.
- Validated YAML syntax of `.github/workflows/ci.yml` and `.pre-commit-config.yaml`; verified `ruff check .` (`All checks passed!`) and `pytest -q` (`90 passed in 34.14s`).

### Phase 8: Demo Assets
- Generated `docs/assets/benchmark_comparison.svg` (`9.5 KB`) directly from `eval/results/test_results.json` (6-system Recall@5, MRR, nDCG@10, and log-scale p50 CPU latency).
- Captured live Streamlit screenshots via Playwright against `streamlit run frontend.py --server.headless true` (`demo_1_sample_load.png`, `demo_2_grounded_qa_preview.png`, `demo_3_abstention_gate.png`) and assembled `docs/assets/demo.gif` (`210.7 KB`, total `docs/assets/` size `640.1 KB`), with zero API keys, `.env` values, or personal paths.
- Added `docs/DEMO_SCRIPT.md`, embedded the demo GIF, screenshots, and benchmark chart in `readme.md`, and updated the `readme.md` Mermaid architecture diagram (`1200/225` chunking, `0.45/0.40/0.15` hybrid weights, `0.65` answerability gate, `sanitize_document_context()`, and multi-provider support).
- Verified `ruff check .` (`All checks passed!`) and `pytest -q` (`90 passed in 44.63s`).

### Phase 9: Documentation & Resume Package
- Rewrote and deduplicated `readme.md` into a single cohesive document matching `config/frozen.json`, `eval/RESULTS.md`, `eval/ERRORS.md`, current multi-provider support, `90 passed` / `89%` coverage, and an honest Known Limitations section.
- Created `docs/ARCHITECTURE.md` (module boundaries, native FAISS + JSON persistence, path-traversal isolation, `sanitize_document_context()`, `normalize_citation_brackets()`, `0.65` answerability gate, and latency/quality trade-offs).
- Created `docs/RESUME_BULLETS.md` (1-line, 2-line, and project summary bullets + 5 technical interview Q&As grounded strictly in `eval/RESULTS.md` and `eval/ERRORS.md`).
- Verified all `43` relative Markdown links across `9` Markdown files resolve, confirmed `make_chart.py`/`capture_demo.py` are absent from the working tree, confirmed `.env` and `eval/corpus/*.pdf` remain gitignored/untracked, and passed `ruff check .` (`All checks passed!`) and `pytest -q` (`90 passed in 40.22s`).

### Phase 10: Final Audit & Handoff
- Fixed `docs/ARCHITECTURE.md`: aligned chunking sweep alternatives to `400 / 75` or `800 / 150` (matching `eval/PROTOCOL.md` & `eval/tuning_log.csv`) and corrected persisted metadata filename to `faiss_store_meta.json` (`{base_name}_meta.json`, matching `backend.py`).
- Audited `git status` and `git ls-files`: `.env`, `.llm_cache/`, `.venv/`, and `eval/corpus/*.pdf` are untracked/gitignored; zero secret-prefix hits (`gsk_`, `AIza`, `nvapi-`, `sk-or-`, `sk-`) in tracked files; legacy untracked `.github/workflows/keep-alive.yml` and `.github/scripts/` remain outside the commit scope.
- Final verification: `ruff check .` (`All checks passed!`), `pytest -q --cov=backend --cov=settings --cov=ui_helpers --cov=eval.metrics --cov-report=term-missing --cov-fail-under=80` (`90 passed in 59.13s`, `88.61%` total coverage), `evaluate_rag.py` (`PASSED`), and `eval_golden_set.py` (`98.0%` RRF Recall@5).
