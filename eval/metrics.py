"""
Retrieval evaluation metrics, quote-hit matching, and bootstrap confidence intervals.
"""

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def normalize_for_match(text: str) -> str:
    """Normalizes case, ligatures, line-break hyphenation, punctuation, and whitespace."""
    if not text:
        return ""
    s = (
        text.replace("\u00a0", " ")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    # Join line-break hyphenation (e.g. "con-\ntext" -> "context")
    s = re.sub(r"([a-zA-Z])-\s*\n\s*([a-zA-Z])", r"\1\2", s)
    s = re.sub(r"-\s+", "", s)
    s = s.lower()
    # Keep alphanumeric and basic separators as word tokens
    tokens = re.findall(r"[a-z0-9]+", s)
    return " ".join(tokens)


def quote_token_coverage(chunk_text: str, quote: str) -> float:
    """Returns the fraction of normalized evidence-quote tokens present in chunk_text."""
    q_tokens = normalize_for_match(quote).split()
    if not q_tokens:
        return 0.0
    c_tokens = set(normalize_for_match(chunk_text).split())
    if not c_tokens:
        return 0.0
    hits = sum(1 for tok in q_tokens if tok in c_tokens)
    return hits / len(q_tokens)


def chunk_hits_evidence(
    chunk_doc_id: str,
    chunk_page: int,
    chunk_text: str,
    evidence_item: Dict[str, Any],
    min_coverage: float = 0.80,
) -> bool:
    """
    A chunk counts as a hit for an evidence item if it matches doc_id & page
    and covers at least min_coverage (default 80%) of normalized quote tokens.
    """
    if chunk_doc_id != evidence_item.get("doc_id"):
        return False
    if int(chunk_page) != int(evidence_item.get("page", -1)):
        return False
    return quote_token_coverage(chunk_text, str(evidence_item.get("quote", ""))) >= min_coverage


def evaluate_question_ranking(
    retrieved_chunks: Sequence[Tuple[str, int, str]],
    evidence: List[Dict[str, Any]],
    min_coverage: float = 0.80,
) -> Dict[str, float]:
    """
    Computes Recall@{1,3,5,10}, MRR, and nDCG@10 for a single answerable question.
    retrieved_chunks: ordered list of (doc_id, page_number, text).
    """
    if not evidence:
        return {
            "recall@1": 0.0,
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "ndcg@10": 0.0,
        }

    n_ev = len(evidence)
    hit_at_rank: List[bool] = []
    matched_ev_by_rank: List[set[int]] = []

    for doc_id, page, text in retrieved_chunks[:10]:
        matched_here = {
            ev_idx
            for ev_idx, ev in enumerate(evidence)
            if chunk_hits_evidence(doc_id, page, text, ev, min_coverage=min_coverage)
        }
        hit_at_rank.append(len(matched_here) > 0)
        matched_ev_by_rank.append(matched_here)

    def _recall_at(k: int) -> float:
        covered: set[int] = set()
        for s in matched_ev_by_rank[:k]:
            covered.update(s)
        return len(covered) / n_ev

    mrr = 0.0
    for idx, is_hit in enumerate(hit_at_rank, start=1):
        if is_hit:
            mrr = 1.0 / idx
            break

    # nDCG@10 with binary gain for each newly covered evidence item (prevents duplicate-chunk inflation)
    dcg = 0.0
    seen_ev: set[int] = set()
    for rank, matched_here in enumerate(matched_ev_by_rank[:10], start=1):
        new_hits = matched_here - seen_ev
        if new_hits:
            dcg += 1.0 / math.log2(rank + 1)
            seen_ev.update(new_hits)

    ideal_hits = min(10, n_ev)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg_10 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall@1": _recall_at(1),
        "recall@3": _recall_at(3),
        "recall@5": _recall_at(5),
        "recall@10": _recall_at(10),
        "mrr": mrr,
        "ndcg@10": ndcg_10,
    }


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Computes mean and percentile 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(np.mean(arr))
    if n == 1:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(arr[indices], axis=1)
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {"mean": mean_val, "ci_low": low, "ci_high": high}


def paired_bootstrap_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Paired bootstrap for (A - B) over matched questions.
    Returns mean_diff, 95% CI, and two-sided bootstrap p-value.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired bootstrap inputs must have the same length.")
    n = len(a)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    diffs = a - b
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = np.mean(diffs[indices], axis=1)
    low = float(np.percentile(boot_diffs, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))

    # Two-sided p-value: proportion of bootstrap diffs crossing 0
    p_le_zero = float(np.mean(boot_diffs <= 0.0))
    p_ge_zero = float(np.mean(boot_diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))
    return {"mean_diff": mean_diff, "ci_low": low, "ci_high": high, "p_value": p_val}
