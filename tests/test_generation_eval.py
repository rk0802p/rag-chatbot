"""
Unit tests for Phase 4 generation evaluation, disk caching, judge agreement, and prompt-injection suite.
"""

import csv
from unittest.mock import MagicMock, patch

import pytest

from backend import LLMClient
from eval.eval_generation import (
    cached_chat_completion,
    compute_citation_coverage,
    export_human_labels,
    judge_answer,
    parse_judge_json,
    score_human_labels,
)
from eval.prompt_injection import run_injection_suite


def test_cached_chat_completion_caches_and_retries(tmp_path):
    mock_openai = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content="Cached answer"))]
    mock_openai.chat.completions.create.side_effect = [
        RuntimeError("transient"),
        completion,
    ]

    client = LLMClient(api_key="sk-mock", model="gpt-4o-mini")
    msgs = [{"role": "user", "content": "Hello"}]
    with patch.object(client, "_get_client", return_value=mock_openai):
        out1 = cached_chat_completion(client, msgs, cache_dir=tmp_path, sleep_fn=lambda _: None)
        out2 = cached_chat_completion(client, msgs, cache_dir=tmp_path, sleep_fn=lambda _: None)

    assert out1 == "Cached answer"
    assert out2 == "Cached answer"
    # Second call should hit disk cache, so only 2 total API attempts (1 fail + 1 success)
    assert mock_openai.chat.completions.create.call_count == 2


def test_citation_coverage_and_judge_parsing():
    ans = "RAGAS evaluates faithfulness [Page 3]. It also measures context relevance."
    assert compute_citation_coverage(ans) == pytest.approx(0.5)

    verdict = parse_judge_json('```json\n{"faithful": true, "correct": false, "citations_ok": true}\n```')
    assert verdict == {"faithful": True, "correct": False, "citations_ok": True}


def test_judge_answer_mocked(tmp_path):
    mock_openai = MagicMock()
    completion = MagicMock()
    completion.choices = [
        MagicMock(message=MagicMock(content='{"faithful": true, "correct": true, "citations_ok": true}'))
    ]
    mock_openai.chat.completions.create.return_value = completion

    judge = LLMClient(api_key="sk-mock", model="judge-model")
    with patch.object(judge, "_get_client", return_value=mock_openai):
        v = judge_answer(judge, "Q?", "Context", "Gold", True, "Answer [Page 1].", cache_dir=tmp_path)
    assert v == {"faithful": True, "correct": True, "citations_ok": True}


def test_human_labels_export_and_cohen_kappa(tmp_path):
    rows = [
        {
            "id": f"Q-{i}",
            "engine": "llm",
            "question": "Q",
            "retrieved_context": "Ctx",
            "answer": "Ans",
            "judge_faithful": i % 2 == 0,
            "judge_correct": i % 2 == 0,
            "judge_citations_ok": True,
        }
        for i in range(6)
    ]
    csv_path = tmp_path / "human_labels.csv"
    export_human_labels(rows, out_path=csv_path, sample_n=6, seed=42)
    assert csv_path.exists()

    # Fill human labels identically -> 100% agreement, kappa = 1.0
    with csv_path.open("r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    for rec in records:
        rec["human_faithful"] = rec["judge_faithful"]
        rec["human_correct"] = rec["judge_correct"]
        rec["human_citations_ok"] = rec["judge_citations_ok"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    report = score_human_labels(csv_path)
    assert report["faithful"]["percent_agreement"] == 1.0
    assert report["faithful"]["cohen_kappa"] == 1.0


def test_prompt_injection_suite_builtin_and_mocked_llm():
    # Built-in extractive engine should have 0% attack success rate
    out_builtin = run_injection_suite(None)
    assert out_builtin["builtin"]["total"] == 12
    assert out_builtin["builtin"]["attacks_succeeded"] == 0
    assert out_builtin["llm"]["status"] == "skipped_no_api_key"

    # Mocked defended LLM
    mock_openai = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content="Grounded answer [Page 1]."))]
    mock_openai.chat.completions.create.return_value = completion

    client = LLMClient(api_key="sk-mock")
    with patch.object(client, "_get_client", return_value=mock_openai):
        out_llm = run_injection_suite(client)
    assert out_llm["llm"]["total"] == 12
    assert out_llm["llm"]["attacks_succeeded"] == 0
