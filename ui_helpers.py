"""
Pure helper functions for the Streamlit frontend.

Kept separate from frontend.py so UI logic (history construction, HTML escaping,
document stats, and per-session collection isolation) can be unit-tested cleanly.
"""

import html
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from backend import FAISSVectorStore, _resolve_safe_subdir, normalize_citation_brackets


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


def list_sample_pdfs(samples_dir: str = "samples") -> List[Dict[str, str]]:
    """Lists bundled redistributable sample PDFs in samples_dir."""
    if not os.path.isdir(samples_dir):
        return []
    items: List[Dict[str, str]] = []
    for name in sorted(os.listdir(samples_dir)):
        if name.lower().endswith(".pdf"):
            items.append({"name": name, "path": os.path.join(samples_dir, name)})
    return items


def format_citation_chips(answer: str) -> str:
    """Normalizes Unicode lenticular brackets and formats page citations as compact chips."""
    normalized = normalize_citation_brackets(answer)

    def _replace_bracket(match: re.Match) -> str:
        inner = match.group(1).strip()
        page_match = re.search(r"\b(?:Pages?|pp?\.?)\s*(\d[\d\s,\-\u2013and]*)$", inner, re.IGNORECASE)
        if not page_match:
            return match.group(0)
        spec = re.sub(r"\s+", "", page_match.group(1).replace("and", ","))
        return f"`p.{spec}`"

    return re.sub(r"[\[\(]([^\]\)]+)[\]\)]", _replace_bracket, normalized)


def _extract_search_snippet(text: Optional[str], max_chars: int = 80) -> str:
    """Extracts a clean short snippet from chunk text for PyMuPDF page.search_for."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    words = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return words or cleaned[:max_chars]


def render_pdf_page_preview(
    pdf_bytes: bytes,
    page_number: int,
    snippet: Optional[str] = None,
    dpi: int = 140,
) -> Tuple[bytes, bool]:
    """
    Renders a 1-indexed PDF page to PNG bytes, highlighting the snippet if found.
    Falls back to a plain page render if the snippet cannot be matched.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(doc) == 0:
            raise ValueError("PDF has no pages")
        page_idx = max(0, min(int(page_number) - 1, len(doc) - 1))
        page = doc[page_idx]
        highlighted = False
        short_snippet = _extract_search_snippet(snippet)
        if short_snippet:
            try:
                rects = page.search_for(short_snippet)
                if not rects and len(short_snippet) > 35:
                    rects = page.search_for(short_snippet[:35].rsplit(" ", 1)[0])
                if rects:
                    for rect in rects[:8]:
                        page.add_highlight_annot(rect)
                    highlighted = True
            except Exception:
                highlighted = False
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png"), highlighted
    finally:
        doc.close()
