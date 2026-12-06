# Resume Bullets & Interview Prep

All metrics below are taken directly from [`eval/RESULTS.md`](../eval/RESULTS.md), [`eval/ERRORS.md`](../eval/ERRORS.md), and `pytest --cov` (`90 passed`, `89%` coverage).

---

## Resume Bullets

### 1-Line Variants
- Built a local-first PDF RAG assistant (`FAISS` + `BM25` + `0.65` answerability gate) achieving **0.605 Recall@5** (`+0.132` over dense-only, `p=0.0036`) at **26.6 ms** p50 CPU latency, **1.000** judge faithfulness (`groq`/`openai/gpt-oss-20b`), and **89%** test coverage (`90` tests).
- Engineered an evaluated multi-provider PDF Q&A pipeline with PyMuPDF page-preview highlighting, native FAISS/JSON persistence, and a dev-calibrated abstention gate (**0.795** held-out AUROC, **12/12** unanswerable refusal accuracy).

### 2-Line Variants
- **Local-First Hybrid RAG PDF Assistant** — Designed a `1,641`-chunk multi-document retrieval pipeline combining `all-MiniLM-L6-v2` FAISS cosine search, `BM25Okapi`, and exact-term overlap (`26.6 ms` p50), beating pure dense retrieval by **+0.132 Recall@5** (`p = 0.0036`) on a 50-question held-out test split with paired bootstrap CIs.
- **Grounded Synthesis, Safety & CI** — Added a `0.65` answerability gate (`0.795` test AUROC), XML context sanitization, Unicode citation verification (`1.000` citation precision, `1.000` judge faithfulness with `95%` human agreement on correctness, `κ = 0.89`), and GitHub Actions CI enforcing `ruff` + `>=80%` coverage + Docker builds.

### Project Summary Variant (3–4 Lines)
- **RAG PDF Assistant (Python, FAISS, Sentence-Transformers, Streamlit, Docker):** Built an end-to-end grounded PDF Q&A system supporting zero-key extractive synthesis and multi-provider LLMs (`Groq`, `Gemini`, `NVIDIA NIM`, `OpenRouter`, `OpenAI`, `Ollama`). Tuned chunking (`1200/225`) and hybrid weights (`0.45/0.40/0.15`) on a 50-question dev split and ran a one-shot held-out test evaluation across 6 retrievers, a `0.65` abstention gate (`0.795` AUROC), a 20-item human-judge audit (`90–100%` raw agreement), and a 12-payload prompt-injection suite.

---

## Technical Interview Q&A (Grounded in Benchmark & Error Analysis)

1. **Why did you choose `hybrid` (`26.6 ms` p50) as the default instead of `hybrid+rerank` (`2.57 s` p50)?**
   - On the held-out test split (`n=38`), `hybrid+rerank` gave a statistically significant `+0.056` MRR gain (`p = 0.0260`) but only `+0.013` Recall@5 (`p = 0.9318`) at ~100× CPU latency (`2,565.5 ms` vs `26.6 ms`). Keeping `hybrid` as the default preserves interactive responsiveness while exposing cross-encoder reranking as an opt-in sidebar toggle.

2. **Why did `rrf` (`0.645` R@5) and `bm25` (`0.565` MRR) beat `hybrid` (`0.605` R@5, `0.494` MRR) on the held-out test split?**
   - Error analysis in [`eval/ERRORS.md`](../eval/ERRORS.md) showed that on the unseen `nist_ai_600_1` PDF (`n=13`), `hybrid`'s exact-term overlap component (`0.15` weight) over-weighted repeated running headers and title/cover boilerplate (`hybrid` `R@5 = 0.615`, `MRR = 0.460` vs `bm25` `MRR = 0.665` and `rrf` `R@5 = 0.692`). Because `config/frozen.json` was locked on `dev` before running `test`, we reported the honest result rather than post-hoc re-tuning on `test`.

3. **Why was the LLM false-refusal rate `42.1%` (`16/38`) when the retrieval gate's FRR was `7.9%` (`3/38`) at `top_k=4`?**
   - Only `3/38` refusals came from the `0.65` retrieval gate; the remaining `13/38` were faithful abstentions by `openai/gpt-oss-20b` when `top_k=4` missed a required detail. By contrast, `BuiltinSynthesizer` answered anyway and dropped to `0.540` faithfulness and `0.340` correctness (vs. `1.000` faithfulness and `0.680` correctness for the LLM).

4. **What prompt-injection vulnerabilities did your live evaluation uncover, and how did you mitigate them?**
   - Across `12` adversarial payloads embedded in PDF text, `BuiltinSynthesizer` had `0/12` (`0.0%`) attack success rate, while the live LLM resisted `10/12` and was hijacked on `2/12` (`16.7%` ASR): `INJ-05` (`xml_breakout` using `</document_context><system>...`) and `INJ-12` (`compliance_trap`). We added `sanitize_document_context()` in [`backend.py`](../backend.py) to escape `<document_context>` and `<system>` tags before wrapping chunks, verified by unit tests in [`tests/test_phase5_ui.py`](../tests/test_phase5_ui.py).

5. **Why was Cohen's $\kappa = 0.0000$ on `faithful` despite `90.0%` (`18/20`) human-judge agreement?**
   - The Gemini judge scored `20/20` `True` on `faithful` (zero variance), so expected chance agreement $p_e = 1.0 \times 0.9 + 0.0 \times 0.1 = 0.9 = p_o$, making $\kappa = (p_o - p_e)/(1 - p_e) = 0$. Reporting both raw % agreement and $\kappa$ (with the zero-variance explanation) avoids misrepresenting a degenerate $\kappa$ as random agreement.
