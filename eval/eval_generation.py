"""
Generation-level evaluation, LLM-as-judge (with disk cache & backoff), and human-judge agreement.

Usage:
  python -m eval.eval_generation --mode run          # Run built-in (+ LLM if configured) on test split & export human_labels.csv
  python -m eval.eval_generation --mode score-labels # Compute % agreement and Cohen's kappa on filled eval/human_labels.csv
"""

import argparse
import csv
import hashlib
import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import numpy as np
from sklearn.metrics import cohen_kappa_score

from backend import (
    LLMClient,
    RAGResponse,
    RetrievalResult,
    _extract_retry_after,
    _is_rate_limit_error,
    query_pdf,
    verify_citations,
)
from eval.run_eval import build_index, extract_corpus_pages, load_manifest, load_questions

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / ".llm_cache"
FROZEN_CONFIG_PATH = ROOT_DIR / "config" / "frozen.json"
RESULTS_PATH = ROOT_DIR / "eval" / "results" / "generation_results.json"
HUMAN_LABELS_PATH = ROOT_DIR / "eval" / "human_labels.csv"

JUDGE_RUBRIC_PROMPT = """You are a strict RAG evaluator. Given a question, retrieved context, gold answer, and model answer, output ONLY valid JSON with boolean fields:
{
  "faithful": true/false,      // Every factual claim in the answer is supported by retrieved_context (or answer is an honest refusal)
  "correct": true/false,       // Answer matches gold_answer (or refuses when answerable=false)
  "citations_ok": true/false   // Cited pages in the answer actually support the claims they are attached to
}"""


def _cache_key(model: str, messages: List[Dict[str, str]], temperature: float) -> str:
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cached_chat_completion(
    client: LLMClient,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    cache_dir: Path = CACHE_DIR,
    max_retries: int = 7,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Calls OpenAI-compatible chat.completions with disk caching, Retry-After support, and exponential backoff."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(client.model, messages, temperature)
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["content"]

    openai_client = client._get_client()
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = openai_client.chat.completions.create(
                model=client.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            cache_file.write_text(
                json.dumps({"model": client.model, "content": content}, ensure_ascii=False),
                encoding="utf-8",
            )
            return content
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                if _is_rate_limit_error(exc):
                    retry_after = _extract_retry_after(exc)
                    wait_s = retry_after if retry_after is not None else min(65.0, 5.0 * (2.0 ** attempt))
                else:
                    wait_s = min(30.0, 2.0 ** attempt)
                sleep_fn(wait_s)
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_exc}")


def _list_groq_models(api_key: str) -> List[str]:
    """Queries Groq's /openai/v1/models endpoint to list active model IDs for the key."""
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key.strip()}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return sorted(m.get("id", "") for m in data.get("data", []) if m.get("id"))


def smoke_check_client(client: LLMClient, role_label: str) -> None:
    """Runs a minimal 1-call connectivity check before starting evaluation loops."""
    openai_client = client._get_client()
    try:
        openai_client.chat.completions.create(
            model=client.model,
            messages=[{"role": "user", "content": "Reply with OK."}],
            temperature=0.0,
            max_tokens=8,
        )
        print(f"[smoke-check] {role_label}: OK (provider={client.provider}, model={client.model})")
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        is_404 = status == 404 or "404" in str(exc) or "model_not_found" in str(exc).lower()
        is_groq = client.provider == "groq" or (client.base_url and "groq.com" in client.base_url)
        extra = ""
        if is_404 and is_groq and client.api_key:
            try:
                active = _list_groq_models(str(client.api_key))
                extra = f" Active Groq models: {active}"
            except Exception as list_exc:
                extra = f" (Failed to list Groq models: {list_exc})"
        raise RuntimeError(
            f"[smoke-check] {role_label} failed (provider={client.provider}, model={client.model}): {exc}.{extra}"
        ) from exc


def compute_citation_coverage(answer: str) -> float:
    """Fraction of non-trivial factual sentences carrying a Page/p. citation."""
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(s.strip()) >= 20 and not s.strip().startswith("*(") and not s.strip().startswith("###")
    ]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if re.search(r"\b(?:Pages?|pp?\.?)\s*\d+", s, re.IGNORECASE))
    return cited / len(sentences)


def compute_citation_precision(answer: str, retrieved: List[RetrievalResult]) -> float:
    """Fraction of cited pages in the answer that appear in the retrieved passage set."""
    v = verify_citations(answer, retrieved)
    cited = v["cited_pages"]
    if not cited:
        return 1.0 if not retrieved else 0.0
    return len(v["valid_citations"]) / len(cited)


def parse_judge_json(raw: str) -> Dict[str, Optional[bool]]:
    """Extracts the JSON rubric verdict from judge output."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"faithful": None, "correct": None, "citations_ok": None}
    try:
        data = json.loads(match.group(0))
        return {
            "faithful": bool(data["faithful"]) if "faithful" in data else None,
            "correct": bool(data["correct"]) if "correct" in data else None,
            "citations_ok": bool(data["citations_ok"]) if "citations_ok" in data else None,
        }
    except Exception:
        return {"faithful": None, "correct": None, "citations_ok": None}


def judge_answer(
    judge_client: LLMClient,
    question: str,
    context_text: str,
    gold_answer: str,
    answerable: bool,
    model_answer: str,
    cache_dir: Path = CACHE_DIR,
) -> Dict[str, Optional[bool]]:
    """Scores faithfulness, correctness, and citation support at temperature=0."""
    user_msg = (
        f"Question: {question}\n"
        f"Answerable: {answerable}\n"
        f"Gold Answer: {gold_answer}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Model Answer:\n{model_answer}"
    )
    raw = cached_chat_completion(
        judge_client,
        messages=[
            {"role": "system", "content": JUDGE_RUBRIC_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=200,
        cache_dir=cache_dir,
    )
    return parse_judge_json(raw)


def is_refusal_text(answer: str, abstained: bool = False) -> bool:
    if abstained:
        return True
    low = answer.lower()
    return (
        "does not contain sufficient information" in low
        or "cannot answer this reliably" in low
        or "insufficient information" in low
    )


def evaluate_engine(
    engine_name: str,
    store: Any,
    questions: List[Dict[str, Any]],
    frozen: Dict[str, Any],
    llm_client: LLMClient,
    judge_client: Optional[LLMClient] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Runs generation evaluation for one engine over the provided questions."""
    rows: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    cit_precs: List[float] = []
    cit_covs: List[float] = []
    tp = fn = tn = fp = 0

    for item in questions:
        t0 = time.perf_counter()
        resp: RAGResponse = query_pdf(
            question=item["question"],
            vector_store=store,
            top_k=4,
            score_threshold=0.0,
            llm_client=llm_client,
            chat_history=item.get("chat_history"),
            rerank=bool(frozen.get("rerank", False)),
            answerability_threshold=float(frozen.get("answerability_threshold", 0.65)),
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        refused = is_refusal_text(resp.answer, resp.abstained)
        if item["answerable"]:
            if refused:
                fn += 1
            else:
                tp += 1
        else:
            if refused:
                tn += 1
            else:
                fp += 1

        c_prec = compute_citation_precision(resp.answer, resp.sources) if not refused else 1.0
        c_cov = compute_citation_coverage(resp.answer) if not refused else 1.0
        cit_precs.append(c_prec)
        cit_covs.append(c_cov)

        verdict = {"faithful": None, "correct": None, "citations_ok": None}
        if judge_client is not None and judge_client.is_configured():
            verdict = judge_answer(
                judge_client=judge_client,
                question=item["question"],
                context_text=resp.context_text,
                gold_answer=item["gold_answer"],
                answerable=item["answerable"],
                model_answer=resp.answer,
            )

        rows.append({
            "id": item["id"],
            "engine": engine_name,
            "question": item["question"],
            "answerable": item["answerable"],
            "gold_answer": item["gold_answer"],
            "retrieved_context": resp.context_text,
            "answer": resp.answer,
            "abstained": resp.abstained,
            "refused": refused,
            "citation_precision": round(c_prec, 4),
            "citation_coverage": round(c_cov, 4),
            "judge_faithful": verdict["faithful"],
            "judge_correct": verdict["correct"],
            "judge_citations_ok": verdict["citations_ok"],
            "latency_ms": round(lat_ms, 2),
        })

    faithful_vals = [1.0 if r["judge_faithful"] else 0.0 for r in rows if r["judge_faithful"] is not None]
    correct_vals = [1.0 if r["judge_correct"] else 0.0 for r in rows if r["judge_correct"] is not None]

    summary = {
        "engine": engine_name,
        "n_questions": len(questions),
        "citation_precision_mean": float(np.mean(cit_precs)) if cit_precs else 0.0,
        "citation_coverage_mean": float(np.mean(cit_covs)) if cit_covs else 0.0,
        "faithfulness_mean": float(np.mean(faithful_vals)) if faithful_vals else None,
        "correctness_mean": float(np.mean(correct_vals)) if correct_vals else None,
        "refusal_accuracy_unanswerable": tn / max(1, tn + fp),
        "false_refusal_rate_answerable": fn / max(1, tp + fn),
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "latency_ms": {
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
        },
    }
    return summary, rows


def export_human_labels(rows: List[Dict[str, Any]], out_path: Path = HUMAN_LABELS_PATH, sample_n: int = 20, seed: int = 42) -> None:
    rng = random.Random(seed)
    sampled = rng.sample(rows, min(sample_n, len(rows)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "engine",
        "question",
        "retrieved_context",
        "answer",
        "judge_faithful",
        "judge_correct",
        "judge_citations_ok",
        "human_faithful",
        "human_correct",
        "human_citations_ok",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sampled:
            writer.writerow({
                "id": r["id"],
                "engine": r["engine"],
                "question": r["question"],
                "retrieved_context": r["retrieved_context"],
                "answer": r["answer"],
                "judge_faithful": r["judge_faithful"] if r["judge_faithful"] is not None else "",
                "judge_correct": r["judge_correct"] if r["judge_correct"] is not None else "",
                "judge_citations_ok": r["judge_citations_ok"] if r["judge_citations_ok"] is not None else "",
                "human_faithful": "",
                "human_correct": "",
                "human_citations_ok": "",
            })


def score_human_labels(csv_path: Path = HUMAN_LABELS_PATH) -> Dict[str, Any]:
    """Computes percent agreement and Cohen's kappa between human_* and judge_* columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Labeling sheet not found: {csv_path}")

    def _parse_bool(val: str) -> Optional[int]:
        v = val.strip().lower()
        if v in ("1", "true", "yes", "y"):
            return 1
        if v in ("0", "false", "no", "n"):
            return 0
        return None

    with csv_path.open("r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    report: Dict[str, Any] = {}
    for field in ("faithful", "correct", "citations_ok"):
        h_vals, j_vals = [], []
        for rec in records:
            hv = _parse_bool(rec.get(f"human_{field}", ""))
            jv = _parse_bool(rec.get(f"judge_{field}", ""))
            if hv is not None and jv is not None:
                h_vals.append(hv)
                j_vals.append(jv)
        if not h_vals:
            report[field] = {"n": 0, "percent_agreement": None, "cohen_kappa": None}
            continue
        agree = sum(1 for h, j in zip(h_vals, j_vals) if h == j) / len(h_vals)
        kappa = float(cohen_kappa_score(h_vals, j_vals)) if len(set(h_vals)) > 1 or len(set(j_vals)) > 1 else 1.0
        report[field] = {
            "n": len(h_vals),
            "percent_agreement": round(agree, 4),
            "cohen_kappa": round(kappa, 4),
        }
    return report


def run_generation_eval() -> None:
    frozen = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
    test_questions = load_questions("test")
    all_doc_ids = [d["doc_id"] for d in load_manifest()]
    pages_by_doc = extract_corpus_pages(all_doc_ids)
    store, _ = build_index(pages_by_doc, int(frozen["chunk_size"]), int(frozen["chunk_overlap"]))

    builtin_client = LLMClient(api_key=None)
    llm_client = LLMClient.from_env("llm")
    judge_client = LLMClient.from_env(
        "judge",
        exclude_provider=llm_client.provider if llm_client.is_configured() else None,
    )
    if not judge_client.is_configured():
        judge_client = llm_client if llm_client.is_configured() else None

    if llm_client.is_configured():
        smoke_check_client(llm_client, "generator")
    if judge_client is not None and judge_client.is_configured():
        smoke_check_client(judge_client, "judge")

    b_summary, b_rows = evaluate_engine("builtin", store, test_questions, frozen, builtin_client, judge_client)
    results: Dict[str, Any] = {"builtin": b_summary}
    export_rows = b_rows

    if llm_client.is_configured():
        l_summary, l_rows = evaluate_engine("llm", store, test_questions, frozen, llm_client, judge_client)
        l_summary["provider"] = llm_client.provider
        l_summary["model"] = llm_client.model
        if judge_client is not None and judge_client.is_configured():
            l_summary["judge_provider"] = judge_client.provider
            l_summary["judge_model"] = judge_client.model
        results["llm"] = l_summary
        export_rows = l_rows
    else:
        results["llm"] = {"status": "skipped_no_api_key"}

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    export_human_labels(export_rows, HUMAN_LABELS_PATH, sample_n=20, seed=42)
    print("Saved generation results to", RESULTS_PATH)
    print("Exported 20-item labeling sheet to", HUMAN_LABELS_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["run", "score-labels"], required=True)
    args = parser.parse_args()
    if args.mode == "run":
        run_generation_eval()
    elif args.mode == "score-labels":
        print(json.dumps(score_human_labels(), indent=2))


if __name__ == "__main__":
    main()
