# 📄 RAG BOT — Local-First Conversational PDF Assistant

[![CI](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)]()
[![Vector DB](https://img.shields.io/badge/vector%20store-FAISS%20Native-orange.svg)]()

A modular **Retrieval-Augmented Generation (RAG)** application for querying PDF documents with page-level citations, hybrid lexical + dense retrieval, offline OCR fallback, and a zero-key built-in extractive mode.

### ⚡ Quickstart

**Option A — Docker Compose (Recommended):**
```bash
docker compose up --build -d
# App opens at http://localhost:8501 (healthcheck: /_stcore/health)
```

**Option B — Makefile (Linux / macOS):**
```bash
make install   # create .venv and install CPU-only dependencies from requirements.lock
make lint      # ruff check .
make test      # pytest -q
make run       # launch Streamlit UI
```

**Option C — Windows PowerShell:**
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.lock
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\streamlit.exe run frontend.py
```

> **Bundled Sample PDFs:** See [samples/README.md](samples/README.md) for license & attribution details (`samples/ragas_paper.pdf` under **CC BY 4.0** by Es et al., EACL 2024; `samples/nist_csf2_excerpt.pdf` Public Domain).

### 🛡️ CI & Quality Gates

Every push and pull request runs [.github/workflows/ci.yml](.github/workflows/ci.yml) on `ubuntu-latest` (Python 3.11, zero API secrets required):
- **Lint (`ruff check .`)**
- **Tests & Coverage (`pytest --cov=backend --cov=settings --cov=ui_helpers --cov=eval.metrics --cov-fail-under=80`)**
- **Offline Smoke Eval (`evaluate_rag.py` + `eval_golden_set.py` with `BuiltinSynthesizer`)**
- **Docker Build (`docker build .` via Buildx)**
- Optional `workflow_dispatch` job (`eval-corpus`) for `eval.fetch_corpus` + `eval.run_eval --mode quick`. Local pre-commit hooks are configured in [.pre-commit-config.yaml](.pre-commit-config.yaml).

---

## 🎬 Live Demo & Benchmarks

![RAG PDF Assistant live demo walkthrough showing sample PDF ingestion, grounded Q&A with citation chips and page preview, and answerability-gate abstention](docs/assets/demo.gif)

<details>
<summary>View individual demo screenshots (Sample Load, Grounded Q&A + Page Preview, Abstention Gate)</summary>

| 1. One-Click Sample PDF Load | 2. Grounded Q&A + Page Preview | 3. Honest Abstention Gate |
|---|---|---|
| ![One-click sample PDF ingestion in Streamlit sidebar](docs/assets/demo_1_sample_load.png) | ![Grounded answer with p.6 and p.7 citation chips and PDF page preview](docs/assets/demo_2_grounded_qa_preview.png) | ![Answerability gate refusing out-of-domain query with 0.627 score below 0.65 threshold](docs/assets/demo_3_abstention_gate.png) |

</details>

![Held-out test split 6-system retrieval quality and p50 CPU latency comparison generated from eval/results/test_results.json](docs/assets/benchmark_comparison.svg)

*Walkthrough script: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | Full evaluation tables: [eval/RESULTS.md](eval/RESULTS.md)*

---

## 📌 Architecture Overview

```mermaid
flowchart TD
    subgraph UI ["Frontend Interface (Streamlit)"]
        Upload["PDF Uploader or<br/>One-Click Sample PDF"]
        ChatInput["Chat Input & Settings<br/>(Top-K, Rerank, Multi-Provider)"]
        ChatHistory["Citation Chips (p.N) +<br/>PyMuPDF Highlighted Preview"]
    end

    subgraph Ingest ["Document Ingestion Pipeline"]
        Extract["PyMuPDF + RapidOCR Fallback<br/>Page-by-page extraction"]
        Chunk["TextChunker<br/>1200 chars / 225 overlap"]
        Embed["all-MiniLM-L6-v2 (384-dim)<br/>+ BM25Okapi Index"]
    end

    subgraph Retrieval ["Hybrid Retrieval & Gate"]
        Hybrid["Weighted Hybrid (0.45 Dense + 0.40 BM25 + 0.15 Overlap)<br/>Optional Cross-Encoder Reranker"]
        Gate{"Top Score >= 0.65<br/>Answerability Gate"}
        Abstain["Honest Abstention<br/>+ Reason Badge"]
    end

    subgraph Synthesis ["Grounded Synthesis & Safety"]
        Sanitize["sanitize_document_context()<br/>Escapes XML breakout tags"]
        Engine["BuiltinSynthesizer or<br/>Groq / Gemini / NIM / OpenRouter / OpenAI"]
        Verify["verify_citations()<br/>Unicode + Bracket Page Check"]
    end

    Upload --> Extract --> Chunk --> Embed
    ChatInput --> Hybrid
    Embed --> Hybrid
    Hybrid --> Gate
    Gate -->|"< 0.65"| Abstain --> ChatHistory
    Gate -->|">= 0.65"| Sanitize --> Engine --> Verify --> ChatHistory
```

---

## 🚀 Key Engineering Highlights

- **Hybrid Retrieval Engine (Dense FAISS + Sparse BM25Okapi):** Combines dense semantic vector search (`all-MiniLM-L6-v2`) with in-memory BM25 lexical search, acronym expansion, and optional cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Zero-Key Built-in Extractive Mode:** Without an API key, `BuiltinSynthesizer` extracts and ranks salient sentences with page numbers directly from retrieved chunks.
- **Multi-Provider LLM Support:** Switch in the sidebar between the built-in extractive engine, OpenAI, Groq, local Ollama / LM Studio, or any OpenAI-compatible endpoint.
- **Citation Cross-Check (LLM Mode):** `verify_citations()` extracts cited page numbers from LLM output and flags any page number not present in the retrieved passage set.
- **Prompt Injection Demarcation:** Retrieved passages are wrapped in `<document_context>` XML tags with explicit system instructions treating document text as untrusted data (`0/12` attacks succeeded in built-in extractive mode; live LLM attack success rate is not yet measured without an API key).
- **Safe Native Persistence:** Uses `faiss.write_index()` / `faiss.read_index()` with JSON metadata and vector-count integrity checks (no `pickle` in the active pipeline).
- **Centralized Configuration:** All defaults (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, `RAG_TOP_K=4`, `RAG_SIMILARITY_THRESHOLD=0.2`) live in `settings.py` and can be overridden via environment variables.

---

## 🏗️ Verified Tech Stack

| Component | Technology | Tested Version & Details |
|---|---|---|
| **Python** | CPython | `3.11.9` |
| **Document Parser** | PyMuPDF + RapidOCR | `pymupdf 2.2`, `rapidocr-onnxruntime 1.4.4` |
| **Embeddings & Reranker** | Sentence Transformers | `sentence-transformers 6.3.0` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) |
| **Vector & Lexical Engine** | FAISS + BM25Okapi | `faiss-cpu 1.16.1` (`IndexFlatIP`) + In-Memory BM25 |
| **LLM Orchestration** | OpenAI SDK | `openai 3.65.0` (OpenAI, Groq, Ollama, LM Studio compatible) |
| **Web Interface** | Streamlit | `streamlit 1.68.0` |
| **Testing & Lint** | Pytest + Ruff | `pytest 9.2.0`, `ruff 0.17.6` |

---

## ⚡ Quick Start

### 1. Clone & Setup Environment

```bash
git clone https://github.com/rk0802p/rag-chatbot.git
cd rag-chatbot

# Create virtual environment (Python 3.11)
python -m venv .venv

# Activate environment
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install pinned dependencies (or use requirements.txt)
pip install -r requirements.lock
```

### 2. Configure Credentials (Optional)

Copy the template environment file:

```bash
cp .env.example .env
```

Set your API key in `.env` (or configure it in the Streamlit sidebar). Without a key, the app defaults to the built-in extractive engine.

### 3. Launch Application

```bash
streamlit run frontend.py
```

Open `http://localhost:8501` in your browser.

---

## 🐳 Docker

The repository includes a single-stage, non-root `Dockerfile`:

```bash
docker build -t rag-chatbot:latest .
docker run -p 8501:8501 --env OPENAI_API_KEY="sk-..." rag-chatbot:latest
```

---

## 🧪 Testing & Development Smoke Benchmarks

### 1. Automated Test Suite (Pytest)

```bash
python -m pytest -v
```

Current baseline: `30 passed in 88.40s` (Python 3.11.9).

### 2. Synthetic Smoke Benchmarks (`evaluate_rag.py`)

> **Note:** The current `evaluate_rag.py` and `eval_golden_set.py` scripts evaluate against a **synthetic, author-written corpus ("Project Nebula")** and are intended as **development smoke tests only**, not a generalizable retrieval benchmark.

```bash
python evaluate_rag.py
```

- **4-Page Synthetic Smoke Test (25 queries, `top_k=4`, `threshold=0.20`):** `P@1 = 100.0% (20/20)`, `Recall@4 = 100.0% (20/20)`, `MRR = 1.000`, `Refusal = 100.0% (5/5)`.
- **50-Question Synthetic Ablation (12 pages, 31 chunks at `chunk_size=360`, `overlap=50`, `top_k=5`):**
  - `BM25-only`: `96.0% (48/50)` Recall@5, `0.920` MRR
  - `Dense-only`: `96.0% (48/50)` Recall@5, `0.897` MRR
  - `RRF (k=60)`: `98.0% (49/50)` Recall@5, `0.915` MRR
  - `RRF + Rerank`: `98.0% (49/50)` Recall@5, `0.960` MRR

### 3. Performance Profiler (`benchmark_performance.py`)

```bash
python benchmark_performance.py
```

Measured on Windows 10 (64-bit), Python 3.11.9, AMD64 12-core CPU:
- Embedding cold-start (`all-MiniLM-L6-v2`): `1.617 s` (warm: `0.003 ms`)
- 25-page synthetic PDF ingestion: `0.161 s` (`170.3 chunks/s`)
- FAISS search (`k=4`, 25 chunks): `p50 = 0.010 ms`, `p99 = 0.027 ms`
- End-to-end retrieval (query encoding + FAISS): `p50 = 10.97 ms`, `p99 = 15.61 ms`

---

## 📂 Repository Structure

```
rag-chatbot/
├── settings.py                # Single source of truth for config & env defaults
├── backend.py                 # Core RAG engine (extraction, chunking, embeddings, FAISS, LLM)
├── frontend.py                # Streamlit web UI
├── evaluate_rag.py            # Synthetic Nebula smoke test & ablation script
├── eval_golden_set.py         # Synthetic 12-page Nebula corpus & 50-question smoke set
├── benchmark_performance.py   # Latency & throughput profiler
├── Dockerfile                 # Single-stage non-root container definition
├── .dockerignore              # Container build exclusion rules
├── requirements.txt           # Top-level dependency constraints
├── requirements.lock          # Pinned dependency lockfile (generated via uv)
├── pyproject.toml             # Ruff lint configuration
├── pytest.ini                 # Pytest configuration
├── .env.example               # Template environment configuration
├── .gitignore                 # Git exclusion rules
├── LICENSE                    # MIT License
├── readme.md                  # Project documentation
├── docs/
│   ├── WORKLOG.md             # Append-only engineering worklog
│   └── social-preview.jpg     # GitHub social preview screenshot
├── eval/
│   └── baseline_before/       # Raw baseline outputs captured before cleanup
└── tests/
    └── test_backend.py        # Unit & integration test suite
```

---

## ⚠️ Known Limitations

1. **Scanned / Image-Only PDFs (OCR Latency):** Image-only pages fall back to offline `RapidOCR` on CPU, which is much slower than native text extraction; complex layouts or handwriting may degrade accuracy.
2. **Tabular Geometry:** Complex multi-column tables are linearized sequentially rather than parsed structurally.
