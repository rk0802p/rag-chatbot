# Test-Split Error Analysis (`hybrid`, `1200/225`, `config/frozen.json`)

Every miss (`Recall@5 < 1.0`) on the 38 answerable questions in the held-out `test` split (`eval/questions.jsonl`) is cataloged below. Total misses: **16 / 38** (`22` full hits, `2` partial multi-chunk hits at `0.50`, `14` zero-hits at `R@5`).

## Summary Counts by Failure Category

| Failure Category | Count | Share of Misses | Question IDs |
|---|---:|---:|---|
| **Title / Boilerplate Keyword Hijack** | 7 | 43.8% | `TEST-001`, `TEST-016`, `TEST-017`, `TEST-029`, `TEST-030`, `TEST-032`, `TEST-034` |
| **OCR Noise (Word Fusion / Spacing)** | 4 | 25.0% | `TEST-005`, `TEST-012`, `TEST-022`, `TEST-037` |
| **Vocabulary Mismatch (Paraphrase)** | 3 | 18.8% | `TEST-013`, `TEST-014`, `TEST-015` |
| **Query Condensation Miss (Follow-up)** | 1 | 6.3% | `TEST-036` |
| **Chunk Boundary Split (Multi-chunk)** | 1 | 6.3% | `TEST-018` |

---

## Every Test-Split Miss

| ID | Doc | Category | R@5 | R@10 | Top-1 Score | Failure Category | Root Cause |
|---|---|---|---:|---:|---:|---|---|
| `TEST-001` | `nist_ai_600_1` | `exact_term` | 0.00 | 0.00 | 0.701 | Title / Boilerplate Hijack | Query includes `"NIST AI 600-1"`; BM25 + overlap boost ranks front-matter/TOC pages (pp. 2–3) above page 8 definition. |
| `TEST-005` | `scanned_ocr_test` | `exact_term` | 0.00 | 1.00 | 0.725 | OCR Noise | RapidOCR fused `"derivedfrom the controlsinNISTSpecialPublication(SP)800-53[8]"`, breaking BM25 exact match and pushing chunk 2 of p. 5 below rank 5. |
| `TEST-012` | `scanned_ocr_test` | `paraphrase` | 0.00 | 0.00 | 0.685 | OCR Noise | RapidOCR merged words on p. 5 (`ProtectingControlledUnclassifiedInformation`), reducing both dense and BM25 alignment with clean paraphrase tokens. |
| `TEST-013` | `pytest_docs` | `paraphrase` | 0.00 | 0.00 | 0.690 | Vocabulary Mismatch | `"every combination of two separate input lists"` shares no lexical tokens with `"parametrized arguments you can stack parametrize decorators"` (p. 60). |
| `TEST-014` | `pytest_docs` | `paraphrase` | 0.00 | 0.00 | 0.738 | Vocabulary Mismatch | `"narrower-lifetime test helper"` vs `"broader scoped fixtures"` (p. 50); `pytest_docs` (1,100 chunks) contains many fixture/test-output pages that outrank p. 50. |
| `TEST-015` | `fed_mpr_2024` | `paraphrase` | 0.00 | 0.00 | 0.738 | Vocabulary Mismatch | Two-clause question pulls p. 18 (`inflation expectations`) instead of p. 28 (`GDP decelerated to 1.4 percent in Q1`). |
| `TEST-016` | `nist_csf2` | `paraphrase` | 0.00 | 0.00 | 0.791 | Title / Boilerplate Hijack | Query mentions `"CSF 2.0"`, boosting front-matter/TOC pages (pp. 2, 5, 24) above Tier 4 table on p. 30. |
| `TEST-017` | `nist_ai_600_1` | `multi_chunk` | 0.50 | 0.50 | 0.669 | Title / Boilerplate Hijack | `"NIST AI 600-1"` in query hijacks top ranks to pp. 2–3; only one of the two evidence pages (p. 8 / p. 12) enters top 5. |
| `TEST-018` | `nist_ai_600_1` | `multi_chunk` | 0.50 | 1.00 | 0.610 | Chunk Boundary Split | Top-5 hits `GV-6.1-005` on p. 25, while `GV-6.1-006` falls in the next chunk (found at rank 6–10, `R@10=1.00`). |
| `TEST-022` | `scanned_ocr_test` | `multi_chunk` | 0.00 | 0.00 | 0.709 | OCR Noise | Fused OCR tokens on p. 1 (`nopatentclaimshavebeenidentified`) and p. 5 prevent quote-token threshold (`>=0.80`) and lexical matching. |
| `TEST-029` | `nist_ai_600_1` | `acronym` | 0.00 | 0.00 | 0.734 | Title / Boilerplate Hijack | `"NIST AI 600-1"` in query matches cover/credits pages (pp. 2–3) higher than p. 8 where `CBRN` is defined. |
| `TEST-030` | `nist_ai_600_1` | `acronym` | 0.00 | 0.00 | 0.722 | Title / Boilerplate Hijack | Same front-matter hijack (`"NIST AI 600-1"` on pp. 2–3) outranking p. 9 (`CSAM` / `NCII`). |
| `TEST-032` | `fed_mpr_2024` | `acronym` | 0.00 | 0.00 | 0.701 | Title / Boilerplate Hijack | `"Monetary Policy Report"` in query matches running headers on pp. 48, 5, 58 instead of p. 12 (`OPEC`). |
| `TEST-034` | `nist_ai_600_1` | `follow_up` | 0.00 | 0.00 | 0.678 | Title / Boilerplate Hijack | Condensed query still contains `"NIST AI 600-1"` from prior turn, pulling pp. 2–3 above p. 10 (`healthcare`). |
| `TEST-036` | `pytest_docs` | `follow_up` | 0.00 | 0.00 | 0.721 | Query Condensation Miss | Built-in heuristic only triggers on `<=6` words or pronouns; `"Which method safely sets dictionary items for the duration of a test?"` (12 words, no pronoun) was not condensed with `"monkeypatch"` from prior turn. |
| `TEST-037` | `scanned_ocr_test` | `follow_up` | 0.00 | 0.00 | 0.728 | OCR Noise | Condensed query hits `scanned_ocr_test` p. 5 chunk 0, while the NARA Executive Agent sentence is in chunk 1 or has fused OCR tokens (`NationalArchivesandRecordsAdministration`). |

---

## Top 3 Failure Modes & Concrete Proposed Fixes

1. **Title / Running-Header Boilerplate Hijack (7/16 misses, 43.8%)**
   - *Why it happens:* PDFs repeat document titles and section names in running headers/footers and front-matter TOCs. `hybrid` applies per-query `overlap_ratio` + BM25 on those repeated title words, allowing pp. 2–3 to outscore the actual answer page. Notice `rrf` (`R@5 = 0.645` vs `hybrid` `0.605`) and `bm25` (`MRR = 0.565`) were less hurt on `nist_ai_600_1` (`rrf` `R@5 = 0.692` vs `hybrid` `0.615`).
   - *Concrete fix:* Strip repeated top/bottom header/footer lines across pages during `PDFProcessor.extract_pages` (lines appearing on `>= 50%` of pages) and dampen `overlap_ratio` on high-document-frequency terms (or use IDF-weighted overlap).
   - *Status:* Implemented, inconclusive on dev: dev has no `nist_ai_600_1`, and the gate shift was one question (`6/12 -> 5/12`). Reverted; needs evaluation on a corpus that exercises it.

2. **OCR Word-Fusion Noise (`RapidOCR` at 130 DPI) (4/16 misses, 25.0%)**
   - *Why it happens:* On dense government PDFs (`NIST SP 800-171r3`), `RapidOCR` merges adjacent words (`derivedfrom`, `ProtectingControlledUnclassifiedInformation`), breaking whitespace tokenization in both BM25 and the 80% token-coverage evaluator.
   - *Concrete fix:* Increase `OCR_DPI` default from `130` to `200` for image-only pages (or add a character n-gram fallback / word-segmentation pass for fused CamelCase/lowercase OCR tokens).

3. **Vocabulary Mismatch on Paraphrases & Heuristic Condensation Gaps (4/16 misses, 25.0%)**
   - *Why it happens:* Pure paraphrases with zero rare-token overlap rely on `all-MiniLM-L6-v2`, which struggles across 1,641 chunks (`dense R@5 = 0.474`); meanwhile, the offline follow-up heuristic misses elliptical questions without explicit pronouns (`"Which method..."`).
   - *Concrete fix:* Use a stronger bi-encoder (`BAAI/bge-small-en-v1.5` or `intfloat/e5-small-v2`) with `hybrid+rerank`, and trigger built-in query condensation on elliptical noun-phrase starters (`"which method"`, `"which one"`, `"what about"`) or nouns with low corpus specificity.
