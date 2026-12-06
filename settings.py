"""
Centralized application configuration loaded from environment variables.

This module is the single source of truth for chunking, retrieval, model,
and upload defaults across backend, frontend, and evaluation scripts.
"""

from dataclasses import dataclass
import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable configuration for the RAG pipeline and UI."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None

    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    similarity_threshold: float = 0.2
    answerability_threshold: float = 0.65
    retrieval_mode: str = "hybrid"
    rrf_k: int = 60

    max_upload_size_mb: int = 25
    ocr_dpi: int = 130


def load_settings() -> Settings:
    """Loads Settings from environment variables with consistent defaults."""
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        llm_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("RAG_TOP_K", "4")),
        similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.2")),
        answerability_threshold=float(os.getenv("RAG_ANSWERABILITY_THRESHOLD", "0.65")),
        retrieval_mode=os.getenv("RAG_RETRIEVAL_MODE", "hybrid"),
        rrf_k=int(os.getenv("RAG_RRF_K", "60")),
        max_upload_size_mb=int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")),
        ocr_dpi=int(os.getenv("OCR_DPI", "130")),
    )


SETTINGS = load_settings()
