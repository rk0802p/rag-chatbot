"""
Real-corpus retrieval evaluation, dev tuning, answerability calibration, and held-out test runner.

Usage:
  python -m eval.run_eval --mode dev-tune   # Dev-only system comparison, sweep, calibration, freeze config
  python -m eval.run_eval --mode test       # Held-out test evaluation (requires config/frozen.json)
  python -m eval.run_eval --mode quick      # Fast dev-subset regression check (< 2 minutes)
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from backend import (
    DocumentChunk,
    EmbeddingManager,
    FAISSVectorStore,
    PDFProcessor,
    TextChunker,
    condense_query,
)
from eval.metrics import (
    bootstrap_ci,
    evaluate_question_ranking,
    paired_bootstrap_diff,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "eval" / "corpus"
QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.jsonl"
RESULTS_DIR = ROOT_DIR / "eval" / "results"
TUNING_LOG_PATH = ROOT_DIR / "eval" / "tuning_log.csv"
FROZEN_CONFIG_PATH = ROOT_DIR / "config" / "frozen.json"

SYSTEMS: List[Tuple[str, str, bool]] = [
    ("bm25", "bm25", False),
    ("dense", "dense", False),
    ("rrf", "rrf", False),
    ("hybrid", "hybrid", False),
    ("rrf+rerank", "rrf", True),
    ("hybrid+rerank", "hybrid", True),
]


def load_questions(split: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] == split:
                items.append(row)
    return items


def load_manifest() -> List[Dict[str, Any]]:
    manifest = json.loads((CORPUS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    return manifest["documents"]


def extract_corpus_pages(doc_ids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    manifest = {d["doc_id"]: d for d in load_manifest()}
    pages_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for doc_id in doc_ids:
        meta = manifest[doc_id]
        pdf_path = CORPUS_DIR / meta["filename"]
        enable_ocr = doc_id == "scanned_ocr_test"
        pages_by_doc[doc_id] = PDFProcessor.extract_pages(str(pdf_path), enable_ocr=enable_ocr)
    return pages_by_doc


def build_index(
    pages_by_doc: Dict[str, List[Dict[str, Any]]],
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[FAISSVectorStore, float]:
    t0 = time.perf_counter()
    all_chunks: List[DocumentChunk] = []
    manifest = {d["doc_id"]: d for d in load_manifest()}
    for doc_id, pages in pages_by_doc.items():
        chunks = TextChunker.chunk_pages(
            pages=pages,
            document_name=manifest[doc_id]["filename"],
            document_id=doc_id,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    embeddings = EmbeddingManager.encode_texts([c.text for c in all_chunks])
    store = FAISSVectorStore(dimension=embeddings.shape[1])
    store.add_chunks(all_chunks, embeddings)
    ingest_sec = time.perf_counter() - t0
    return store, ingest_sec


def evaluate_system(
    store: FAISSVectorStore,
    questions: List[Dict[str, Any]],
    mode: str,
    rerank: bool,
    hybrid_weights: Optional[Tuple[float, float, float]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    per_q_metrics: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    top1_scores_answerable: List[float] = []
    top1_scores_unanswerable: List[float] = []
    misses: List[Dict[str, Any]] = []

    for item in questions:
        raw_q = item["question"]
        history = item.get("chat_history")
        search_q = condense_query(raw_q, chat_history=history, llm_client=None)

        t0 = time.perf_counter()
        q_vec = EmbeddingManager.encode_query(search_q)
        results = store.similarity_search(
            query_embedding=q_vec,
            query_text=search_q,
            top_k=top_k,
            score_threshold=0.0,
            mode=mode,
            rerank=rerank,
            hybrid_weights=hybrid_weights,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        top1_score = float(results[0].score) if results else 0.0
        if item["answerable"]:
            top1_scores_answerable.append(top1_score)
            ranked = [(r.chunk.document_id, r.chunk.page_number, r.chunk.text) for r in results]
            m = evaluate_question_ranking(ranked, item["evidence"], min_coverage=0.80)
            m["id"] = item["id"]
            m["category"] = item["category"]
            m["doc_id"] = item["doc_id"]
            m["top1_score"] = top1_score
            per_q_metrics.append(m)
            if m["recall@5"] < 1.0:
                misses.append({
                    "id": item["id"],
                    "doc_id": item["doc_id"],
                    "category": item["category"],
                    "question": item["question"],
                    "search_query": search_q,
                    "recall@5": m["recall@5"],
                    "recall@10": m["recall@10"],
                    "top1_score": top1_score,
                    "evidence": item["evidence"],
                    "top5_retrieved": [
                        {
                            "doc_id": r.chunk.document_id,
                            "page": r.chunk.page_number,
                            "score": r.score,
                            "text_preview": r.chunk.text[:220],
                        }
                        for r in results[:5]
                    ],
                })
        else:
            top1_scores_unanswerable.append(top1_score)

    metric_keys = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@10"]
    summary_ci = {
        k: bootstrap_ci([m[k] for m in per_q_metrics], n_resamples=10000, seed=42)
        for k in metric_keys
    }

    by_category: Dict[str, Dict[str, float]] = {}
    cats = sorted({m["category"] for m in per_q_metrics})
    for cat in cats:
        cat_rows = [m for m in per_q_metrics if m["category"] == cat]
        by_category[cat] = {
            "count": len(cat_rows),
            "recall@5": float(np.mean([r["recall@5"] for r in cat_rows])),
            "mrr": float(np.mean([r["mrr"] for r in cat_rows])),
            "ndcg@10": float(np.mean([r["ndcg@10"] for r in cat_rows])),
        }

    return {
        "n_answerable": len(per_q_metrics),
        "n_unanswerable": len(top1_scores_unanswerable),
        "metrics": summary_ci,
        "by_category": by_category,
        "latency_ms": {
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
        },
        "per_question": per_q_metrics,
        "top1_scores_answerable": top1_scores_answerable,
        "top1_scores_unanswerable": top1_scores_unanswerable,
        "misses_at_5": misses,
    }


def calibrate_answerability_threshold(
    pos_scores: List[float],
    neg_scores: List[float],
) -> Dict[str, Any]:
    y_true = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    y_score = np.array(pos_scores + neg_scores, dtype=np.float64)
    auroc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    best_thresh = 0.2
    best_bal_acc = -1.0
    best_stats: Dict[str, float] = {}

    for th in np.unique(np.round(thresholds, 3)):
        if np.isinf(th):
            continue
        pred_ans = y_score >= th
        tp = int(np.sum((pred_ans == 1) & (y_true == 1)))
        fn = int(np.sum((pred_ans == 0) & (y_true == 1)))
        tn = int(np.sum((pred_ans == 0) & (y_true == 0)))
        fp = int(np.sum((pred_ans == 1) & (y_true == 0)))

        ans_recall = tp / max(1, tp + fn)
        refusal_recall = tn / max(1, tn + fp)
        refusal_prec = tn / max(1, tn + fn)
        false_refusal_rate = fn / max(1, tp + fn)
        bal_acc = 0.5 * (ans_recall + refusal_recall)

        # Prefer thresholds that keep false-refusal rate <= 20% while maximizing balanced accuracy
        if false_refusal_rate <= 0.20 and bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_thresh = float(th)
            best_stats = {
                "balanced_accuracy": bal_acc,
                "refusal_precision": refusal_prec,
                "refusal_recall": refusal_recall,
                "false_refusal_rate": false_refusal_rate,
            }

    if best_bal_acc < 0:
        # Fallback to Youden's J if no threshold satisfies false_refusal_rate <= 0.20
        j_idx = int(np.argmax(tpr - fpr))
        best_thresh = float(round(thresholds[j_idx], 3))

    return {
        "auroc": auroc,
        "chosen_threshold": best_thresh,
        "dev_operating_point": best_stats,
    }


def eval_gate_on_scores(pos_scores: List[float], neg_scores: List[float], threshold: float) -> Dict[str, Any]:
    y_true = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    y_score = np.array(pos_scores + neg_scores, dtype=np.float64)
    auroc = float(roc_auc_score(y_true, y_score))
    pred_ans = y_score >= threshold
    tp = int(np.sum((pred_ans == 1) & (y_true == 1)))
    fn = int(np.sum((pred_ans == 0) & (y_true == 1)))
    tn = int(np.sum((pred_ans == 0) & (y_true == 0)))
    fp = int(np.sum((pred_ans == 1) & (y_true == 0)))
    return {
        "auroc": auroc,
        "threshold": threshold,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "refusal_precision": tn / max(1, tn + fn),
        "refusal_recall": tn / max(1, tn + fp),
        "false_refusal_rate": fn / max(1, tp + fn),
    }


def run_dev_tune() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    dev_questions = load_questions("dev")
    dev_doc_ids = sorted({d["doc_id"] for d in load_manifest() if d["split_assignment"] == "dev_and_test"})
    pages_by_doc = extract_corpus_pages(dev_doc_ids)

    tuning_rows: List[Dict[str, Any]] = []

    # 1. All 6 systems on default chunk_size=800, overlap=150
    store_800, ingest_sec = build_index(pages_by_doc, chunk_size=800, chunk_overlap=150)
    print(f"Dev index (800/150): {store_800.index.ntotal} chunks in {ingest_sec:.2f}s")

    sys_results: Dict[str, Dict[str, Any]] = {}
    for label, mode, rerank in SYSTEMS:
        res = evaluate_system(store_800, dev_questions, mode=mode, rerank=rerank)
        sys_results[label] = res
        m = res["metrics"]
        print(
            f"  [dev 800/150] {label:<14} | R@5={m['recall@5']['mean']:.3f} "
            f"| MRR={m['mrr']['mean']:.3f} | nDCG@10={m['ndcg@10']['mean']:.3f} "
            f"| p50={res['latency_ms']['p50']:.1f}ms"
        )
        tuning_rows.append({
            "stage": "system_comparison",
            "system": label,
            "chunk_size": 800,
            "chunk_overlap": 150,
            "hybrid_weights": "0.45,0.40,0.15" if "hybrid" in label else "n/a",
            "recall@1": round(m["recall@1"]["mean"], 4),
            "recall@5": round(m["recall@5"]["mean"], 4),
            "mrr": round(m["mrr"]["mean"], 4),
            "ndcg@10": round(m["ndcg@10"]["mean"], 4),
            "p50_ms": round(res["latency_ms"]["p50"], 2),
            "p95_ms": round(res["latency_ms"]["p95"], 2),
        })

    # Pick best system by dev Recall@5, then MRR
    best_sys_label = max(
        sys_results.keys(),
        key=lambda k: (
            sys_results[k]["metrics"]["recall@5"]["mean"],
            sys_results[k]["metrics"]["mrr"]["mean"],
        ),
    )
    best_mode, best_rerank = next((m, r) for lbl, m, r in SYSTEMS if lbl == best_sys_label)

    # 2. Chunk-size sweep {400/75, 800/150, 1200/225} on best system
    chunk_configs = [(400, 75), (800, 150), (1200, 225)]
    chunk_sweep_results: Dict[str, Any] = {}
    for cs, ov in chunk_configs:
        if cs == 800:
            res = sys_results[best_sys_label]
            n_chunks = store_800.index.ntotal
        else:
            st_cs, _ = build_index(pages_by_doc, chunk_size=cs, chunk_overlap=ov)
            n_chunks = st_cs.index.ntotal
            res = evaluate_system(st_cs, dev_questions, mode=best_mode, rerank=best_rerank)
        m = res["metrics"]
        chunk_sweep_results[f"{cs}/{ov}"] = {"chunks": n_chunks, "metrics": m, "latency_ms": res["latency_ms"]}
        print(
            f"  [dev sweep {best_sys_label}] {cs}/{ov} ({n_chunks} chunks) | "
            f"R@5={m['recall@5']['mean']:.3f} | MRR={m['mrr']['mean']:.3f}"
        )
        tuning_rows.append({
            "stage": "chunk_sweep",
            "system": best_sys_label,
            "chunk_size": cs,
            "chunk_overlap": ov,
            "hybrid_weights": "0.45,0.40,0.15" if "hybrid" in best_sys_label else "n/a",
            "recall@1": round(m["recall@1"]["mean"], 4),
            "recall@5": round(m["recall@5"]["mean"], 4),
            "mrr": round(m["mrr"]["mean"], 4),
            "ndcg@10": round(m["ndcg@10"]["mean"], 4),
            "p50_ms": round(res["latency_ms"]["p50"], 2),
            "p95_ms": round(res["latency_ms"]["p95"], 2),
        })

    best_cs_key = max(
        chunk_sweep_results.keys(),
        key=lambda k: (
            chunk_sweep_results[k]["metrics"]["recall@5"]["mean"],
            chunk_sweep_results[k]["metrics"]["mrr"]["mean"],
        ),
    )
    best_cs, best_ov = map(int, best_cs_key.split("/"))

    # 3. Hybrid weight tuning on dev (using chosen chunk_size/overlap)
    st_best, _ = (store_800, 0.0) if best_cs == 800 else build_index(pages_by_doc, best_cs, best_ov)
    weight_grid = [
        (0.45, 0.40, 0.15),
        (0.55, 0.30, 0.15),
        (0.35, 0.50, 0.15),
        (0.50, 0.45, 0.05),
    ]
    best_weights = (0.45, 0.40, 0.15)
    best_w_score = (-1.0, -1.0)
    for w in weight_grid:
        res_w = evaluate_system(
            st_best, dev_questions, mode="hybrid", rerank=best_rerank, hybrid_weights=w
        )
        m = res_w["metrics"]
        sc = (m["recall@5"]["mean"], m["mrr"]["mean"])
        if sc > best_w_score:
            best_w_score = sc
            best_weights = w
        tuning_rows.append({
            "stage": "weight_grid",
            "system": "hybrid+rerank" if best_rerank else "hybrid",
            "chunk_size": best_cs,
            "chunk_overlap": best_ov,
            "hybrid_weights": f"{w[0]},{w[1]},{w[2]}",
            "recall@1": round(m["recall@1"]["mean"], 4),
            "recall@5": round(m["recall@5"]["mean"], 4),
            "mrr": round(m["mrr"]["mean"], 4),
            "ndcg@10": round(m["ndcg@10"]["mean"], 4),
            "p50_ms": round(res_w["latency_ms"]["p50"], 2),
            "p95_ms": round(res_w["latency_ms"]["p95"], 2),
        })

    # Write tuning_log.csv
    with TUNING_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tuning_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tuning_rows)

    # Calibrate answerability gate on dev using the chosen config (on shipped hybrid or best system)
    chosen_res = evaluate_system(
        st_best,
        dev_questions,
        mode=best_mode,
        rerank=best_rerank,
        hybrid_weights=best_weights if best_mode == "hybrid" else None,
    )
    gate_cal = calibrate_answerability_threshold(
        chosen_res["top1_scores_answerable"],
        chosen_res["top1_scores_unanswerable"],
    )

    # Paired bootstrap comparisons on dev (best vs dense, best vs bm25, hybrid vs dense)
    paired_dev = {
        f"{best_sys_label}_vs_dense_recall@5": paired_bootstrap_diff(
            [m["recall@5"] for m in sys_results[best_sys_label]["per_question"]],
            [m["recall@5"] for m in sys_results["dense"]["per_question"]],
        ),
        f"{best_sys_label}_vs_bm25_recall@5": paired_bootstrap_diff(
            [m["recall@5"] for m in sys_results[best_sys_label]["per_question"]],
            [m["recall@5"] for m in sys_results["bm25"]["per_question"]],
        ),
        "hybrid_vs_dense_mrr": paired_bootstrap_diff(
            [m["mrr"] for m in sys_results["hybrid"]["per_question"]],
            [m["mrr"] for m in sys_results["dense"]["per_question"]],
        ),
    }

    frozen_cfg = {
        "best_system": best_sys_label,
        "mode": best_mode,
        "rerank": best_rerank,
        "chunk_size": best_cs,
        "chunk_overlap": best_ov,
        "hybrid_weights": list(best_weights),
        "answerability_threshold": gate_cal["chosen_threshold"],
        "dev_auroc": round(gate_cal["auroc"], 4),
        "seed": 42,
    }
    FROZEN_CONFIG_PATH.write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    dev_out = {
        "split": "dev",
        "systems_800_150": {k: {kk: vv for kk, vv in v.items() if kk != "per_question"} for k, v in sys_results.items()},
        "chunk_sweep": chunk_sweep_results,
        "paired_bootstrap": paired_dev,
        "answerability_calibration": gate_cal,
        "frozen_config": frozen_cfg,
    }
    (RESULTS_DIR / "dev_results.json").write_text(json.dumps(dev_out, indent=2), encoding="utf-8")
    print("Saved config/frozen.json, eval/tuning_log.csv, and eval/results/dev_results.json")


def run_test() -> None:
    if not FROZEN_CONFIG_PATH.exists():
        raise RuntimeError("config/frozen.json not found! Run --mode dev-tune and commit frozen.json first.")
    frozen = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    test_questions = load_questions("test")
    all_doc_ids = [d["doc_id"] for d in load_manifest()]
    pages_by_doc = extract_corpus_pages(all_doc_ids)

    cs = int(frozen["chunk_size"])
    ov = int(frozen["chunk_overlap"])
    hw = tuple(frozen["hybrid_weights"])
    store, ingest_sec = build_index(pages_by_doc, chunk_size=cs, chunk_overlap=ov)
    print(f"Test index ({cs}/{ov}, all {len(all_doc_ids)} docs): {store.index.ntotal} chunks in {ingest_sec:.2f}s")

    sys_results: Dict[str, Dict[str, Any]] = {}
    for label, mode, rerank in SYSTEMS:
        res = evaluate_system(
            store,
            test_questions,
            mode=mode,
            rerank=rerank,
            hybrid_weights=hw if mode == "hybrid" else None,
        )
        sys_results[label] = res
        m = res["metrics"]
        print(
            f"  [TEST {cs}/{ov}] {label:<14} | R@5={m['recall@5']['mean']:.3f} "
            f"| MRR={m['mrr']['mean']:.3f} | nDCG@10={m['ndcg@10']['mean']:.3f} "
            f"| p50={res['latency_ms']['p50']:.1f}ms | p95={res['latency_ms']['p95']:.1f}ms"
        )

    best_label = frozen["best_system"]
    paired_test = {
        f"{best_label}_vs_dense_recall@5": paired_bootstrap_diff(
            [m["recall@5"] for m in sys_results[best_label]["per_question"]],
            [m["recall@5"] for m in sys_results["dense"]["per_question"]],
        ),
        f"{best_label}_vs_bm25_recall@5": paired_bootstrap_diff(
            [m["recall@5"] for m in sys_results[best_label]["per_question"]],
            [m["recall@5"] for m in sys_results["bm25"]["per_question"]],
        ),
        "hybrid+rerank_vs_hybrid_mrr": paired_bootstrap_diff(
            [m["mrr"] for m in sys_results["hybrid+rerank"]["per_question"]],
            [m["mrr"] for m in sys_results["hybrid"]["per_question"]],
        ),
        "hybrid+rerank_vs_hybrid_recall@5": paired_bootstrap_diff(
            [m["recall@5"] for m in sys_results["hybrid+rerank"]["per_question"]],
            [m["recall@5"] for m in sys_results["hybrid"]["per_question"]],
        ),
    }

    # Dedicated slices for unseen-doc (nist_ai_600_1) and OCR (scanned_ocr_test)
    slices: Dict[str, Dict[str, Any]] = {}
    for slice_doc in ["nist_ai_600_1", "scanned_ocr_test"]:
        slices[slice_doc] = {}
        for label, _, _ in SYSTEMS:
            rows = [m for m in sys_results[label]["per_question"] if m["doc_id"] == slice_doc]
            slices[slice_doc][label] = {
                "count": len(rows),
                "recall@5": float(np.mean([r["recall@5"] for r in rows])) if rows else 0.0,
                "mrr": float(np.mean([r["mrr"] for r in rows])) if rows else 0.0,
                "ndcg@10": float(np.mean([r["ndcg@10"] for r in rows])) if rows else 0.0,
            }

    gate_test = eval_gate_on_scores(
        sys_results[best_label]["top1_scores_answerable"],
        sys_results[best_label]["top1_scores_unanswerable"],
        threshold=float(frozen["answerability_threshold"]),
    )

    test_out = {
        "split": "test",
        "frozen_config": frozen,
        "total_chunks": store.index.ntotal,
        "ingest_sec": round(ingest_sec, 3),
        "systems": {k: {kk: vv for kk, vv in v.items() if kk != "per_question"} for k, v in sys_results.items()},
        "slices": slices,
        "paired_bootstrap": paired_test,
        "answerability_gate_test": gate_test,
    }
    (RESULTS_DIR / "test_results.json").write_text(json.dumps(test_out, indent=2), encoding="utf-8")
    print("Saved eval/results/test_results.json")


def run_quick() -> None:
    """Fast dev-subset check (ragas_paper, nist_csf2, fed_mpr_2024) for CI regression gate."""
    frozen = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8")) if FROZEN_CONFIG_PATH.exists() else {}
    chunk_size = int(frozen.get("chunk_size", 800))
    chunk_overlap = int(frozen.get("chunk_overlap", 150))
    mode = str(frozen.get("mode", "hybrid"))
    rerank = bool(frozen.get("rerank", False))
    raw_weights = frozen.get("hybrid_weights")
    hybrid_weights = tuple(float(w) for w in raw_weights) if raw_weights else None

    quick_docs = ["ragas_paper", "nist_csf2", "fed_mpr_2024"]
    dev_questions = [item for item in load_questions("dev") if item["doc_id"] in quick_docs]
    pages_by_doc = extract_corpus_pages(quick_docs)
    store, _ = build_index(pages_by_doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    res = evaluate_system(
        store,
        dev_questions,
        mode=mode,
        rerank=rerank,
        hybrid_weights=hybrid_weights,
    )
    r5 = res["metrics"]["recall@5"]["mean"]
    mrr = res["metrics"]["mrr"]["mean"]
    print(
        f"[eval-quick] {len(dev_questions)} dev questions on 3 docs "
        f"({mode}, {chunk_size}/{chunk_overlap}) | Recall@5={r5:.3f} | MRR={mrr:.3f}"
    )
    if FROZEN_CONFIG_PATH.exists():
        # Sanity gate: quick dev Recall@5 should stay >= 0.70
        if r5 < 0.70:
            raise SystemExit(f"eval-quick regression: Recall@5={r5:.3f} < 0.70")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev-tune", "test", "quick"], required=True)
    args = parser.parse_args()
    if args.mode == "dev-tune":
        run_dev_tune()
    elif args.mode == "test":
        run_test()
    elif args.mode == "quick":
        run_quick()


if __name__ == "__main__":
    main()
