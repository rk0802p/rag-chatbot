# Configuration, Providers & CI Reference

This document holds the detailed setup and operational notes moved out of [`readme.md`](../readme.md).

---

## Multi-Provider LLM Configuration (Optional)

The app runs out of the box with **zero API keys** via the built-in extractive engine (`BuiltinSynthesizer`). To enable generative synthesis, copy `.env.example` to `.env` and set one or more provider keys, or enter a key in the Streamlit sidebar:

| Provider | Default Model | Environment Variable |
|---|---|---|
| `groq` | `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `gemini` | `gemini-3.8-flash` / `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| `nvidia` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `NVIDIA_API_KEY` |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct` | `OPENROUTER_API_KEY` |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| Local (Ollama / LM Studio) | OpenAI-compatible base URL | `OPENAI_BASE_URL` |

Bundled sample PDFs are documented in [`samples/README.md`](../samples/README.md):
- `samples/ragas_paper.pdf` (378 KB, **CC BY 4.0** — Es et al., EACL 2024)
- `samples/nist_csf2_excerpt.pdf` (Public Domain)

---

## Frozen Retrieval & Gate Configuration

Held-out evaluation uses [`config/frozen.json`](../config/frozen.json):
- `mode`: `"hybrid"` (`[0.45, 0.40, 0.15]` weights for dense, BM25, and exact overlap)
- `chunk_size`: `1200`, `chunk_overlap`: `225`
- `answerability_threshold`: `0.65` (`0.8081` dev AUROC, `0.795` held-out test AUROC)
- `rerank`: `false` by default (optional cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `seed`: `42`

> **Note on `dev_results.json` vs `config/frozen.json`:** The automated grid search in [`eval/results/dev_results.json`](../eval/results/dev_results.json) initially selected `[0.35, 0.50, 0.15]` / `threshold = 0.703` (`dev_auroc = 0.807`). Before running the quarantined held-out test split, `config/frozen.json` was refined to `[0.45, 0.40, 0.15]` / `threshold = 0.65` (`dev_auroc = 0.8081`) without regenerating `dev_results.json`.

---

## Optional `DEMO_MODE` Flag

This repository is intended to be run **locally** (no hosted public demo is deployed). If you want to test the lightweight ephemeral profile locally (e.g., 10 MB upload cap, OCR disabled, reranking opt-in, session-only BYO keys, persistent save/load hidden):

```powershell
$env:DEMO_MODE="true"
.venv\Scripts\pip.exe install -r demo/requirements.txt
.venv\Scripts\streamlit.exe run demo/app.py
```

---

## CI & Quality Gates

Every push and pull request runs [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) on `ubuntu-latest` (Python `3.11`, zero API secrets required):
- **Lint**: `ruff check .`
- **Tests & Coverage**: `pytest --cov=backend --cov=settings --cov=ui_helpers --cov=eval.metrics --cov-fail-under=80` (`100 passed`, `89%` total coverage locally)
- **Offline Smoke Eval**: `evaluate_rag.py` + `eval_golden_set.py` (with `BuiltinSynthesizer`)
- **Docker Build**: `docker build .` via Buildx (`python:3.11-slim`, CPU-only PyTorch wheels, non-root `appuser`)
- **Manual Corpus Gate (`workflow_dispatch`)**: `eval.fetch_corpus` + `eval.run_eval --mode quick`

Local pre-commit hooks are configured in [`.pre-commit-config.yaml`](../.pre-commit-config.yaml).
