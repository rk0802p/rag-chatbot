# Baseline Before Cleanup

Captured on `2026-12-06` on branch `cleanup/credibility` (before any code edits).
Environment: Windows 10 (64-bit), Python 3.11.9 (`.venv`), AMD64 12-CPU host.

## 1. Test Suite (`python -m pytest -v`)
- **Result**: `30 passed, 1 warning in 88.40s (0:01:28)`
- **Warning**: `FutureWarning` from `import fitz` (`The fitz API is deprecated... Use import pymupdf instead.`)
- **Raw output**: [pytest.txt](pytest.txt)

## 2. Evaluation (`python evaluate_rag.py`)
Note: Synthetic author-written Nebula corpus (4-page and 12-page PDFs).
- **4-Page IR Benchmark (25 queries, `top_k=4`, `score_threshold=0.20`, offline mode)**:
  - Top-1 Page Accuracy (`P@1`): `100.0% (20/20)`
  - Top-K Page Recall (`Recall@4`): `100.0% (20/20)`
  - Mean Reciprocal Rank (`MRR`): `1.000`
  - Unrelated / Out-of-Domain Refusal: `100.0% (5/5)`
- **50-Question Multi-Chunk Ablation (12 pages, 31 chunks at `chunk_size=360`, `overlap=50`, `top_k=5`)**:
  - `BM25-only`: Recall@5 `96.0% (48/50)`, MRR `0.920`, Exact-Term R@5 `100.0%`, Semantic R@5 `88.2%`
  - `Dense-only`: Recall@5 `96.0% (48/50)`, MRR `0.897`, Exact-Term R@5 `94.4%`, Semantic R@5 `94.1%`
  - `RRF (k=60)`: Recall@5 `98.0% (49/50)`, MRR `0.915`, Exact-Term R@5 `100.0%`, Semantic R@5 `94.1%`
  - `RRF + Rerank`: Recall@5 `98.0% (49/50)`, MRR `0.960`, Exact-Term R@5 `100.0%`, Semantic R@5 `94.1%`
  - Note: Shipped default `hybrid` mode is not included in this ablation.
- **Raw output**: [evaluate_rag.txt](evaluate_rag.txt)

## 3. Performance Benchmark (`python benchmark_performance.py`)
- **Embedding Model Cold-Start (`all-MiniLM-L6-v2`)**: `1.617 s` (warm singleton: `0.003 ms`)
- **25-page synthetic PDF (20.3 KB, 25 chunks)**:
  - Extract: `9.02 ms` | Chunking: `0.12 ms` | Encoding: `0.147 s` (`170.3 chunks/s`) | Indexing: `5.12 ms` | Total ingest: `0.161 s`
- **Retrieval Latency (25-page index, `k=4`)**:
  - FAISS search: `p50 = 0.010 ms`, `p95 = 0.012 ms`, `p99 = 0.027 ms`
  - Full retrieval (query encode + FAISS): `p50 = 10.97 ms`, `p95 = 15.15 ms`, `p99 = 15.61 ms`
- **Persistence I/O (25 vectors)**:
  - Save: `18.38 ms` (`.index`: `37.5 KB`, `_meta.json`: `11.1 KB`) | Load: `42.27 ms`
- **Raw output**: [benchmark_performance.txt](benchmark_performance.txt)
