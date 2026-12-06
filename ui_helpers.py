"""
Pure helper functions for the Streamlit frontend.

Kept separate from frontend.py so UI logic (history construction, HTML escaping,
document stats, and per-session collection isolation) can be unit-tested cleanly.
"""

import html
from typing import Any, Dict, List, Optional

from backend import FAISSVectorStore, _resolve_safe_subdir


def build_llm_history(
    messages: List[Dict[str, Any]],
    current_question: Optional[str] = None,
    max_turns: int = 4,
) -> List[Dict[str, str]]:
    """
    Extracts recent user/assistant turns for LLM context without duplicating
    the current user question.
    """
    cleaned: List[Dict[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})

    if current_question is not None and cleaned:
        last = cleaned[-1]
        if last["role"] == "user" and last["content"] == current_question.strip():
            cleaned = cleaned[:-1]

    if max_turns <= 0:
        return []
    return cleaned[-max_turns:]


def compute_doc_stats(store: Optional[FAISSVectorStore]) -> Dict[str, int]:
    """Computes chunk and document counts for the active vector store."""
    if store is None:
        return {"chunks": 0, "documents": 0}
    return {
        "chunks": int(store.index.ntotal),
        "documents": len(store.list_documents()),
    }


def format_citation_html(
    idx: int,
    page_number: int,
    score: float,
    chunk_id: str,
    text: str,
) -> str:
    """Renders a citation card with all document-derived fields HTML-escaped."""
    safe_chunk_id = html.escape(str(chunk_id), quote=True)
    safe_text = html.escape(str(text), quote=True)
    return (
        f'<div class="citation-box">'
        f"<b>Citation #{int(idx)}</b> — <i>Page {int(page_number)}</i> "
        f"(Relevance: <code>{float(score):.3f}</code>)<br/>"
        f"<small>Chunk ID: <code>{safe_chunk_id}</code></small><br/>"
        f'<p style="margin-top: 6px;">"{safe_text}"</p>'
        f"</div>"
    )


def get_session_collections_dir(session_id: str, base_dir: str = "collections") -> str:
    """Returns a path-traversal-safe per-session directory under base_dir."""
    return _resolve_safe_subdir(base_dir, session_id)
