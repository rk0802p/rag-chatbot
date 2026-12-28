# RAG Chatbot — Local-First PDF Assistant

[![CI](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/rag-chatbot/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)]()
[![FAISS](https://img.shields.io/badge/vector%20store-FAISS%20Native-orange.svg)]()

**A local-first PDF RAG assistant that answers questions with highlighted page citations, hybrid dense+BM25 retrieval, and a calibrated abstention gate — running offline with zero API keys or with optional LLM providers.**

---

## Demo Recording (Full Local App)

![Full local Streamlit app walkthrough: uploading a public PDF, asking a question, opening the highlighted cited page preview, and refusing an unanswerable question](docs/assets/demo.gif)

- **Video:** [docs/assets/local_app_demo.mp4](docs/assets/local_app_demo.mp4) (recorded locally via Playwright on the full app using the zero-key built-in engine)
- **Benchmark Chart:** [docs/assets/benchmark_comparison.svg](docs/assets/benchmark_comparison.svg)

---

## Key Results

Evaluated on a **6-document, 1,641-chunk** real public corpus (`50` dev / `50` held-out test, frozen config in [`config/frozen.json`](config/frozen.json)).

| Metric | Result | Notes |
|---|---:|---|
| **Hybrid Recall@5** (held-out, `n=38`) | **0.605** [0.447, 0.750] | **+0.132** vs. dense-only `0.474` (`p = 0.0036`) |
| **Reranked MRR** (`hybrid+rerank`) | **0.550** [0.408, 0.693] | **+0.056** vs. `hybrid` `0.494` (`p = 0.0260`) |
| **CPU Latency** (`hybrid` / `dense`) | **26.6 ms** / **12.2 ms** p50 | `hybrid+rerank`: `2,565.5 ms` p50 |
| **Answerability Gate (`0.65`)** | **0.795** test AUROC | `0.8081` dev; `6/12` refused, `4/38` FRR (`top_k=10`) |
| **LLM Faithfulness / Citation Precision** | **1.000** / **1.000** | `groq` (`openai/gpt-oss-20b`), `gemini-3.5-flash-lite` judge |
| **LLM Refusal / Correctness** | **12/12** / **0.680** | vs. built-in extractive: `6/12` / `0.340` |
| **Human-Judge Agreement** (`n=20`) | **95%** correct (`κ=0.894`) | `100%` citations (`κ=1.000`), `90%` faithful (zero-var `κ=0`) |
| **Prompt Injection ASR** (`12` payloads) | **0/12** built-in · **1/12** post-fix LLM | `nvidia` blocked `INJ-05`; `groq` was `2/12` pre-sanitization |
| **Tests & Coverage** | **100 passed** · **89%** | Enforced in CI (`--cov-fail-under=80`, `ruff check .`) |

---

## Features

- **Hybrid Retrieval & Optional Reranking:** Weighted `FAISS` dense (`all-MiniLM-L6-v2`) + `BM25Okapi` + exact overlap (`0.45 / 0.40 / 0.15`), optional cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`).
- **Calibrated Abstention Gate (`0.65`):** Refuses low-confidence / out-of-domain questions with an explicit reason instead of hallucinating.
- **Grounded Citations + Page Highlighting:** Inline page chips, HTML-escaped citation cards, and PyMuPDF page previews with matched snippets highlighted.
- **Zero-Key Default or Multi-Provider LLM:** Works offline with `BuiltinSynthesizer`, or connect `Groq`, `Gemini`, `NVIDIA NIM`, `OpenRouter`, `OpenAI`, or local `Ollama`/`LM Studio`.
- **Offline OCR & Persistence:** `RapidOCR` fallback for scanned PDFs and safe native FAISS + JSON collection save/load (no unsafe pickles).
- **Security Hardening:** XML tag sanitization (`sanitize_document_context()`), Unicode citation verification, and XSS-safe HTML escaping.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI<br/>Upload / Sample PDF · Chat · Page Preview"]
    Ingest["PyMuPDF + RapidOCR Fallback<br/>Chunking (1200 / 225) · FAISS + BM25"]
    Retrieve["Hybrid Retrieval (0.45 / 0.40 / 0.15)<br/>Optional Cross-Encoder Reranker"]
    Gate{"Score >= 0.65?"}
    Abstain["Honest Abstention + Reason"]
    Synth["sanitize_document_context()<br/>BuiltinSynthesizer or LLM Provider"]
    Verify["verify_citations() + Highlighted Preview"]

    UI --> Ingest --> Retrieve --> Gate
    Gate -->|"< 0.65"| Abstain --> UI
    Gate -->|">= 0.65"| Synth --> Verify --> UI
```

Deep dive: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Quick Start

### Local (Linux / macOS)
```bash
make install   # create .venv and install CPU-only deps from requirements.lock
make run       # launch at http://localhost:8501
```

### Local (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.lock
.venv\Scripts\streamlit.exe run frontend.py
```

### Docker
```bash
docker compose up --build -d
# App opens at http://localhost:8501 (healthcheck: /_stcore/health)
```

Optional `.env` provider keys, `DEMO_MODE` flag, and CI details are in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

---

## How It Was Evaluated

1. **Quarantined real-corpus split:** 6 public PDFs (`1,641` chunks), `100` questions split `50` dev / `50` held-out test (`10,000` paired bootstrap resamples).
2. **Generation & human audit:** `groq` (`openai/gpt-oss-20b`) vs. `BuiltinSynthesizer`, judged by `gemini-3.5-flash-lite` on full context, audited against `20` human-labeled rows.
3. **Adversarial safety:** `12`-payload PDF prompt-injection suite across built-in and live LLM engines.

Full protocol, tables, and failure taxonomy: [eval/PROTOCOL.md](eval/PROTOCOL.md) · [eval/RESULTS.md](eval/RESULTS.md) · [eval/ERRORS.md](eval/ERRORS.md)

---

## Known Limitations

- **Running-header hijack on unseen docs:** Exact-overlap weighting boosted repeated boilerplate on `nist_ai_600_1` (`hybrid` `R@5 = 0.615` vs. `rrf` `0.692`).
- **Low-DPI OCR:** `RapidOCR` at `130` DPI degrades on `scanned_ocr_test` (`R@5 = 0.200` across retrievers).
- **Conservative LLM refusals at `top_k=4`:** `16/38` (`42.1%`) false refusals (`3` from the `0.65` gate, `13` faithful abstentions after retrieval misses).
- **Prompt injection post-fix coverage:** `INJ-05` (`xml_breakout`) was blocked on `nvidia` (`1/12` ASR; `INJ-12` succeeded); `groq` has not been re-run post-sanitization.
- **Zero-variance judge column:** `faithful` scored `20/20` `True` in human audit, making Cohen's κ degenerate (`0.0000`) despite `90%` agreement.

---

## Project Structure

```text
rag-chatbot/
├── backend.py            # Ingestion, chunking, FAISS+BM25 hybrid search, gate, synthesis
├── frontend.py           # Streamlit UI: uploads, sample PDFs, streaming, citation previews
├── settings.py           # Frozen defaults + multi-provider .env resolution
├── ui_helpers.py         # HTML escaping, citation chips, PyMuPDF page highlighting
├── config/frozen.json    # Frozen retrieval & answerability-gate parameters
├── samples/              # Bundled public sample PDFs (CC BY 4.0 / Public Domain)
├── eval/                 # Corpus scripts, metrics, bootstrap CIs, judge, injection suite
├── tests/                # 100 unit, regression, eval, generation, and AppTest tests
├── docs/                 # ARCHITECTURE.md, CONFIGURATION.md, WORKLOG.md, assets/
├── Dockerfile            # Multi-stage CPU-only python:3.11-slim non-root container
├── docker-compose.yml    # One-command local run with persistent hf_cache volume
└── Makefile              # install, lint, test, run, eval-quick, docker targets
```

---

## License

MIT License — see [LICENSE](LICENSE).
