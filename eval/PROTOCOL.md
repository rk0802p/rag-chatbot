# Evaluation & Tuning Protocol

This protocol governs all retrieval tuning, threshold calibration, and held-out test evaluation for `rag-chatbot` (Phase 3).

## 1. Split Quarantine Rules
- **Dev Split (`split == "dev"`, 50 questions: 38 answerable, 12 unanswerable):** Used exclusively for system comparison, chunk-size sweep, hybrid weight tuning, and answerability-gate calibration.
- **Test Split (`split == "test"`, 50 questions: 38 answerable, 12 unanswerable):** Strictly quarantined during development. Contains two unseen documents (`nist_ai_600_1`, `scanned_ocr_test`) and zero page overlap with `dev` on shared documents (`ragas_paper`, `nist_csf2`, `pytest_docs`, `fed_mpr_2024`).
- The test split is executed **only once** after `config/frozen.json` is written and committed.

## 2. Hit Definition & Metrics
- **Quote-Hit Rule:** A retrieved chunk hits an evidence item `{doc_id, page, quote}` iff `chunk.document_id == doc_id`, `chunk.page_number == page`, and `quote_token_coverage(chunk.text, quote) >= 0.80` after case/whitespace/ligature/hyphenation normalization.
- **Ranking Metrics:** `Recall@1`, `Recall@3`, `Recall@5`, `Recall@10`, `MRR`, and `nDCG@10` evaluated at `score_threshold = 0.0` (top-10 candidates) so ranking quality is measured independently of the abstention gate.
- **Confidence Intervals:** 95% percentile bootstrap CIs (`10,000` resamples, `seed=42`) over questions; paired bootstrap (`10,000` resamples, `seed=42`) for system differences.
- **Latency:** Per-query retrieval wall-clock latency (`p50`, `p95` in ms).

## 3. Dev Tuning Grid
1. **Systems compared on identical chunks (`chunk_size=800`, `overlap=150`):**
   `bm25`, `dense`, `rrf`, `hybrid` (shipped default), `rrf+rerank`, `hybrid+rerank`.
2. **Chunk-size sweep on best retrieval system:** `chunk_size in {400, 800, 1200}` with proportional overlap `{75, 150, 225}`.
3. **Hybrid fusion weight grid (`w_dense`, `w_bm25`, `w_overlap`):**
   `(0.45, 0.40, 0.15)` (baseline), `(0.55, 0.30, 0.15)`, `(0.35, 0.50, 0.15)`, `(0.50, 0.45, 0.05)`.
4. **Selection Criterion:** Primary = `dev` `Recall@5`, tie-breaker = `dev` `MRR` and `p95` latency. Every run is logged to `eval/tuning_log.csv`.

## 4. Answerability Gate Calibration (Dev Only)
- Using `dev` top-1 retrieval scores on the selected system, compute ROC/AUROC for `answerable` vs `unanswerable` and select an operating threshold maximizing F1 / balanced refusal accuracy without excessive false refusals.
- Freeze all chosen parameters in `config/frozen.json` and commit before running `test`.

## 5. Default-Path Latency Trade-off (Dev Finding)
- At `1200/225` on `dev`, `hybrid+rerank` improves `MRR` (`0.7823` vs `0.6475`) and `nDCG@10` (`0.8040` vs `0.6947`) over `hybrid`, but increases CPU retrieval latency by ~167× (`p50 = 2609.4 ms` vs `15.6 ms`).
- Therefore `config/frozen.json` keeps `rerank: false` (`hybrid` with `[0.45, 0.40, 0.15]`, `chunk_size=1200`, `chunk_overlap=225`) as the default interactive path, while `hybrid+rerank` remains available as an opt-in sidebar toggle and is reported in the 6-system test comparison.
