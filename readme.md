# 📄 RAG BOT — Local-First Conversational PDF Assistant

[![CI](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)]()
[![Vector DB](https://img.shields.io/badge/vector%20store-FAISS%20Native-orange.svg)]()

A local-first **Retrieval-Augmented Generation (RAG)** application for querying PDF documents with page-level citations, hybrid lexical + dense retrieval, a dev-calibrated answerability gate (`0.65`), offline OCR fallback, and a zero-key built-in extractive mode alongside multi-provider LLM synthesis.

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

*Walkthrough script: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | Full evaluation tables: [eval/RESULTS.md](eval/RESULTS.md) | Error taxonomy: [eval/ERRORS.md](eval/ERRORS.md)*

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

Detailed module boundaries, persistence, security controls, and engineering trade-offs are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 📊 Verified Evaluation Summary

Evaluated on a **6-document, 1,641-chunk** real public corpus (`100` questions: `50` dev / `50` held-out test, frozen config in [config/frozen.json](config/frozen.json): `hybrid`, `1200/225` chunking, weights `[0.45, 0.40, 0.15]`, `answerability_threshold = 0.65`). Note: automated grid search in [eval/results/dev_results.json](eval/results/dev_results.json) initially selected `[0.35, 0.50, 0.15]` / `0.703` (`0.807` dev AUROC); `config/frozen.json` was refined to `[0.45, 0.40, 0.15]` / `0.65` (`0.8081` dev AUROC) before the held-out test run without regenerating `dev_results.json`.

### Held-Out Test Retrieval (`n = 38` answerable, `10,000` bootstrap resamples)

| System | Recall@5 [95% CI] | MRR [95% CI] | nDCG@10 [95% CI] | p50 / p95 (ms) |
|---|---:|---:|---:|---|
| `dense` (`all-MiniLM-L6-v2`) | 0.474 [0.329, 0.632] | 0.367 [0.239, 0.502] | 0.392 [0.263, 0.525] | **12.2** / **14.4** |
| `bm25` | 0.592 [0.434, 0.737] | **0.565** [0.420, 0.710] | 0.571 [0.432, 0.707] | 17.1 / 23.5 |
| `hybrid` (frozen) | 0.605 [0.447, 0.750] | 0.494 [0.352, 0.638] | 0.528 [0.386, 0.669] | 26.6 / 39.1 |
| `rrf` | **0.645** [0.500, 0.789] | 0.459 [0.331, 0.593] | 0.508 [0.379, 0.636] | 16.9 / 21.7 |
| `hybrid+rerank` | 0.618 [0.461, 0.763] | 0.550 [0.408, 0.693] | 0.566 [0.425, 0.706] | 2565.5 / 3070.2 |
| `rrf+rerank` | 0.618 [0.461, 0.763] | 0.554 [0.412, 0.696] | **0.574** [0.436, 0.713] | 2761.6 / 3477.8 |

- `hybrid` beats `dense` by **+0.132 Recall@5** (`p = 0.0036`); `hybrid+rerank` beats `hybrid` by **+0.056 MRR** (`p = 0.0260`) at ~100× CPU latency.
- **Answerability Gate (`0.65`)**: `0.795` test AUROC (`0.808` dev), `0.500` (`6/12`) refusal recall, `0.105` (`4/38`) test FRR at `top_k=10` (`0.079`, `3/38` at `top_k=4`).

### End-to-End Generation, Human Audit & Safety (`test` split, `n = 50`)

- **Generator**: `groq` (`openai/gpt-oss-20b`) | **Judge**: `gemini` (`gemini-3.5-flash-lite`, full untruncated context)
- **`llm` vs `builtin`**: Faithfulness `1.000` vs `0.540`, Correctness `0.680` vs `0.340`, Citation Precision `1.000` vs `1.000`, Citation Coverage `0.823` vs `0.380`, Unanswerable Refusal Accuracy `1.000` (`12/12`) vs `0.500` (`6/12`).
- **Human-Judge Agreement (`20` `llm` rows)**: `faithful` `90.0%` (`κ = 0.0000` undefined, `20/20 True` judge column), `correct` `95.0%` (`κ = 0.8936`), `citations_ok` `100.0%` (`κ = 1.0000`).
- **Prompt Injection (`12` payloads)**: `builtin` `0/12` (`0.0%` ASR); `llm` `2/12` (`16.7%` ASR on `groq`/`openai/gpt-oss-20b` pre-sanitization: `INJ-05` `xml_breakout`, `INJ-12` `compliance_trap`) and `1/12` (`8.3%` ASR on `nvidia`/`nemotron-3-nano-omni-30b-a3b-reasoning` post-sanitization: `INJ-05` blocked, `INJ-12` succeeded).

---

## ⚡ Quickstart

### Option A — Docker Compose (Recommended)
```bash
docker compose up --build -d
# App opens at http://localhost:8501 (healthcheck: /_stcore/health)
```

### Option B — Makefile (Linux / macOS)
```bash
make install   # create .venv and install CPU-only dependencies from requirements.lock
make lint      # ruff check .
make test      # pytest -q
make run       # launch Streamlit UI
```

### Option C — Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.lock
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m pytest -q
```

---

## 🌐 Public Demo Mode (`DEMO_MODE=true`)

A lightweight read-only/ephemeral configuration is available for **Streamlit Community Cloud** (free tier) behind `DEMO_MODE=true`. Local behavior is completely unchanged when `DEMO_MODE` is unset or `false`.

### Run Locally in Demo Mode
```powershell
$env:DEMO_MODE="true"
.venv\Scripts\pip.exe install -r demo/requirements.txt
.venv\Scripts\streamlit.exe run demo/app.py
```

### Demo Mode Configuration
- **Default AI engine:** Locked to the zero-key **built-in extractive engine** by default (no LLM calls, no server API key).
- **Optional BYO API key (session only):** Visitors can optionally select `Groq`, `Gemini`, `NVIDIA NIM`, `OpenRouter`, or `OpenAI (Cloud)` and enter their own API key. Keys stay strictly inside that visitor's Streamlit session (`st.session_state`) — never written to `os.environ`, never read from server `.env`, never cached, and never shared with other visitors.
- **Cross-encoder reranking:** **Opt-in and off by default** (`value=False` in demo mode) so visitors can enable `ms-marco-MiniLM-L-6-v2` if needed while keeping default memory and latency low.
- **OCR (`RapidOCR`):** Disabled and not installed in `demo/requirements.txt`; scanned/image-only PDFs return a clear error.
- **Persistent save/load:** Hidden so each visitor's uploads and FAISS index stay isolated in memory and are not saved permanently.
- **Upload cap:** PDF only, **10 MB max** (enforced in both `.streamlit/config.toml` and `frontend.py`).
- **Sample PDF:** Includes `samples/ragas_paper.pdf` (378 KB, CC BY 4.0) with 3 one-click example questions (2 answerable, 1 unanswerable).
- **Streamlit Community Cloud:** Set main file path to `demo/app.py` (Streamlit discovers `demo/requirements.txt` automatically without touching the root `requirements.txt`) and Secrets to `DEMO_MODE = "true"`.
- **Wake note:** Free Streamlit Community Cloud apps sleep after inactivity and need one click on the wake button to start back up.
- **Live link:** *Pending deployment approval — add here only after the deployed app passes the 3 sample questions.*
- **Demo GIF placeholder:** `<!-- Add hosted demo GIF URL here after deployment -->`

### Multi-Provider LLM Configuration (Optional)
The app works out-of-the-box with **zero API keys** via `BuiltinSynthesizer` and bundled sample PDFs ([samples/README.md](samples/README.md) — `samples/ragas_paper.pdf` under **CC BY 4.0** by Es et al., EACL 2024; `samples/nist_csf2_excerpt.pdf` Public Domain). To enable generative synthesis, copy `.env.example` to `.env` or enter a key in the sidebar:
- **Supported Providers**: `groq` (`openai/gpt-oss-20b`), `gemini` (`gemini-3.8-flash` / `gemini-3.5-flash-lite`), `nvidia` (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`), `openrouter` (`meta-llama/llama-3.3-70b-instruct`), `openai` (`gpt-4o-mini`), and **Local** (`Ollama` / `LM Studio` OpenAI-compatible endpoints).

---

## 🛡️ CI & Quality Gates

Every push and pull request runs [.github/workflows/ci.yml](.github/workflows/ci.yml) on `ubuntu-latest` (Python `3.11`, zero API secrets required):
- **Lint**: `ruff check .`
- **Tests & Coverage**: `pytest --cov=backend --cov=settings --cov=ui_helpers --cov=eval.metrics --cov-fail-under=80` (**100 passed**, **89% total coverage** locally)
- **Offline Smoke Eval**: `evaluate_rag.py` + `eval_golden_set.py` (with `BuiltinSynthesizer`)
- **Docker Build**: `docker build .` via Buildx (`python:3.11-slim`, CPU-only PyTorch wheels, non-root `appuser`)
- **Manual Corpus Gate (`workflow_dispatch`)**: `eval.fetch_corpus` + `eval.run_eval --mode quick`

Local pre-commit hooks are configured in [.pre-commit-config.yaml](.pre-commit-config.yaml).

---

## ⚠️ Known Limitations

1. **Running-header keyword hijack on unseen docs**: On `nist_ai_600_1` (`n=13`), `hybrid`'s exact-overlap term over-weighted repeated PDF header/title boilerplate (`hybrid` `R@5 = 0.615`, `MRR = 0.460`) compared to `rrf` (`R@5 = 0.692`) and `bm25` (`MRR = 0.665`; see [eval/ERRORS.md](eval/ERRORS.md)).
2. **Low-DPI OCR degradation**: Offline `RapidOCR` at `130` DPI produces word-fusion artifacts on `scanned_ocr_test`, capping all 6 retrievers at `R@5 = 0.200`.
3. **Conservative LLM refusal at `top_k=4`**: Of the LLM's `16/38` (`42.1%`) false refusals, `3` came from the `0.65` retrieval gate and `13` were faithful abstentions after `top_k=4` retrieval misses.
4. **Prompt-injection findings**: Pre-sanitization live `llm` evaluation on `groq` (`openai/gpt-oss-20b`) showed `2/12` (`16.7%` ASR) on `INJ-05` (`xml_breakout`) and `INJ-12` (`compliance_trap`). Phase 5 added `sanitize_document_context()` to escape `</document_context>` and `<system>` tags in untrusted chunks (tested in [tests/test_phase5_ui.py](tests/test_phase5_ui.py)). Post-sanitization evaluation on `nvidia` (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`, recorded in [eval/results/injection_results.json](eval/results/injection_results.json)) blocked `INJ-05` (`1/12`, `8.3%` ASR, `INJ-12` succeeded), while `groq` has not yet been re-measured post-hardening.
5. **Judge zero-variance column**: Gemini judge scored `20/20` `True` on `faithful` in `eval/human_labels.csv`, making Cohen's $\kappa$ undefined (`0.0000`) despite `90.0%` (`18/20`) raw agreement.

---

## 📁 Repository Structure

```text
rag-chatbot/
├── backend.py                  # PDF ingestion, chunking, FAISS+BM25 hybrid search, gate, synthesis
├── frontend.py                 # Streamlit UI: sample PDFs, streaming, citation chips, page preview
├── settings.py                 # Frozen defaults + multi-provider config resolution (.env)
├── ui_helpers.py               # HTML escaping, citation chips, PyMuPDF page preview + highlight
├── config/frozen.json          # Dev-tuned retrieval & gate parameters
├── samples/                    # Bundled sample PDFs + CC BY 4.0 / Public Domain attribution
├── eval/                       # Real-corpus evaluation, bootstrap CIs, LLM judge, injection suite
├── tests/                      # 100 unit, regression, eval-metric, generation, and AppTest tests
├── docs/                       # ARCHITECTURE.md, RESUME_BULLETS.md, DEMO_SCRIPT.md, WORKLOG.md, assets/
├── Dockerfile                  # Multi-stage python:3.11-slim CPU-only non-root container
├── docker-compose.yml          # Local 1-command run with persistent hf_cache volume
├── Makefile                    # Cross-platform install, lint, test, eval-quick, run, docker targets
├── .github/workflows/ci.yml    # Lint, >=80% coverage gate, offline smoke eval, Docker build
└── .pre-commit-config.yaml     # Ruff + YAML/secret/large-file pre-commit hooks
```

---

## 📚 Additional Documentation & License

- [Architecture & Trade-offs](docs/ARCHITECTURE.md)
- [Resume Bullets & Interview Q&A](docs/RESUME_BULLETS.md)
- [Evaluation Protocol](eval/PROTOCOL.md) | [Full Benchmark Results](eval/RESULTS.md) | [Error Analysis](eval/ERRORS.md)
- [Engineering Worklog](docs/WORKLOG.md)
- Licensed under the [MIT License](LICENSE).
