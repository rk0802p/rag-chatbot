"""
Unit tests for eval/metrics.py (quote-hit matching, IR metrics, bootstrap CIs).
"""

import pytest
from eval.metrics import (
    bootstrap_ci,
    chunk_hits_evidence,
    evaluate_question_ranking,
    normalize_for_match,
    paired_bootstrap_diff,
    quote_token_coverage,
)


def test_normalize_for_match_ligatures_and_hyphenation():
    raw = "Con-\ntext relevance and con\ufb01dently \ufb02owing."
    norm = normalize_for_match(raw)
    assert "context" in norm
    assert "confidently" in norm
    assert "flowing" in norm


def test_quote_token_coverage_boundaries():
    quote = "alpha beta gamma delta epsilon"
    # 4/5 = 0.80 -> hit
    assert quote_token_coverage("alpha beta gamma delta", quote) == pytest.approx(0.80)
    # 3/5 = 0.60 -> miss
    assert quote_token_coverage("alpha beta gamma", quote) == pytest.approx(0.60)
    # Empty edge cases
    assert quote_token_coverage("anything", "") == 0.0
    assert quote_token_coverage("", quote) == 0.0


def test_chunk_hits_evidence_doc_page_and_threshold():
    ev = {"doc_id": "doc1", "page": 3, "quote": "one two three four five"}
    assert chunk_hits_evidence("doc1", 3, "one two three four", ev) is True
    assert chunk_hits_evidence("doc1", 3, "one two three", ev) is False
    assert chunk_hits_evidence("doc2", 3, "one two three four five", ev) is False
    assert chunk_hits_evidence("doc1", 4, "one two three four five", ev) is False


def test_evaluate_question_ranking_multi_evidence():
    ev = [
        {"doc_id": "d1", "page": 1, "quote": "first evidence"},
        {"doc_id": "d1", "page": 2, "quote": "second evidence"},
    ]
    ranked = [
        ("d1", 5, "unrelated"),
        ("d1", 1, "first evidence here"),
        ("d1", 1, "duplicate first evidence"),
        ("d1", 2, "second evidence here"),
    ]
    scores = evaluate_question_ranking(ranked, ev)
    assert scores["recall@1"] == 0.0
    assert scores["recall@3"] == 0.5
    assert scores["recall@5"] == 1.0
    assert scores["mrr"] == pytest.approx(0.5)
    assert 0.0 < scores["ndcg@10"] < 1.0


def test_bootstrap_ci_and_paired_diff():
    a = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ci = bootstrap_ci(a, n_resamples=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    diff = paired_bootstrap_diff(a, b, n_resamples=1000, seed=42)
    assert diff["mean_diff"] == pytest.approx(0.875)
    assert diff["ci_low"] > 0.0
    assert diff["p_value"] < 0.01
