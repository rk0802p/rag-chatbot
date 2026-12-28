"""
Centralized application configuration loaded from environment variables.

This module is the single source of truth for chunking, retrieval, model,
and upload defaults across backend, frontend, and evaluation scripts.
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)
FROZEN_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "frozen.json"


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata for an OpenAI-compatible LLM provider."""

    name: str
    key_env: str
    base_url: Optional[str]
    default_model: str


PROVIDER_SPECS: Dict[str, ProviderSpec] = {
    "groq": ProviderSpec(
        name="groq",
        key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-20b",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        key_env="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-3.8-flash",
    ),
    "nvidia": ProviderSpec(
        name="nvidia",
        key_env="NVIDIA_API_KEY",
        base_url="https://integrate.api.nvidia.com/v1",
        # meta/llama-3.3-70b-instruct retired (410 Gone) on NIM
        default_model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct",
    ),
    "openai": ProviderSpec(
        name="openai",
        key_env="OPENAI_API_KEY",
        base_url=None,
        default_model="gpt-4o-mini",
    ),
}

_LLM_AUTO_ORDER: Tuple[str, ...] = ("groq", "gemini", "nvidia", "openrouter", "openai")
_JUDGE_AUTO_ORDER: Tuple[str, ...] = ("gemini", "groq", "openrouter", "nvidia", "openai")


@dataclass(frozen=True)
class ResolvedProvider:
    """Resolved credentials and endpoint for an LLM or judge role."""

    provider: str
    api_key: Optional[str]
    base_url: Optional[str]
    model: str
    default_headers: Dict[str, str] = field(default_factory=dict)

    @property
    def is_configured(self) -> bool:
        if self.base_url and any(local in self.base_url for local in ("localhost", "127.0.0.1", "0.0.0.0")):
            return True
        return bool(self.api_key and self.api_key.strip())


def _provider_has_credentials(provider_name: str) -> bool:
    spec = PROVIDER_SPECS.get(provider_name)
    if not spec:
        return False
    val = os.getenv(spec.key_env, "").strip()
    if val:
        return True
    if provider_name == "openai":
        base = os.getenv("OPENAI_BASE_URL", "").strip()
        if any(local in base for local in ("localhost", "127.0.0.1", "0.0.0.0")):
            return True
    return False


def resolve_provider_config(role: str = "llm", exclude_provider: Optional[str] = None) -> ResolvedProvider:
    """Resolves provider, endpoint, API key, and model from environment variables."""
    load_dotenv()
    role_norm = role.strip().lower()
    if role_norm not in ("llm", "judge"):
        raise ValueError(f"Unknown provider role: {role}")

    if role_norm == "llm":
        explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        explicit_model = os.getenv("LLM_MODEL", "").strip()
        order = _LLM_AUTO_ORDER
    else:
        explicit_provider = os.getenv("JUDGE_PROVIDER", "").strip().lower()
        explicit_model = os.getenv("JUDGE_MODEL", "").strip()
        order = _JUDGE_AUTO_ORDER

    provider_name = explicit_provider
    if not provider_name:
        available = [p for p in order if _provider_has_credentials(p)]
        if exclude_provider:
            distinct = [p for p in available if p != exclude_provider]
            if distinct:
                available = distinct
        provider_name = available[0] if available else "openai"

    if provider_name not in PROVIDER_SPECS:
        raise ValueError(
            f"Unsupported {role_norm} provider '{provider_name}'. "
            f"Supported: {', '.join(PROVIDER_SPECS.keys())}"
        )

    spec = PROVIDER_SPECS[provider_name]
    api_key = (os.getenv(spec.key_env) or "").strip() or None
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None if provider_name == "openai" else spec.base_url

    if explicit_model:
        model = explicit_model
    elif provider_name == "openai" and os.getenv("OPENAI_MODEL", "").strip():
        model = os.getenv("OPENAI_MODEL", "").strip()
    else:
        model = spec.default_model

    headers: Dict[str, str] = {}
    if provider_name == "openrouter":
        referer = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
        title = os.getenv("OPENROUTER_X_TITLE", "").strip()
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title

    return ResolvedProvider(
        provider=provider_name,
        api_key=api_key,
        base_url=base_url,
        model=model,
        default_headers=headers,
    )


@dataclass(frozen=True)
class Settings:
    """Immutable configuration for the RAG pipeline and UI."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None

    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    similarity_threshold: float = 0.2
    answerability_threshold: float = 0.65
    retrieval_mode: str = "hybrid"
    rerank: bool = False
    hybrid_weights: Tuple[float, float, float] = (0.45, 0.4, 0.15)
    rrf_k: int = 60

    max_upload_size_mb: int = 25
    ocr_dpi: int = 130
    demo_mode: bool = False


def load_frozen_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads frozen retrieval/gate defaults from config/frozen.json with safe fallback."""
    target = Path(config_path) if config_path is not None else FROZEN_CONFIG_PATH
    if not target.exists():
        logger.warning(f"Frozen config not found at '{target}'; falling back to built-in defaults.")
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            logger.warning(f"Frozen config at '{target}' is not a JSON object; falling back to built-in defaults.")
            return {}
        return data
    except Exception as exc:
        logger.warning(f"Failed to parse frozen config at '{target}': {exc}; falling back to built-in defaults.")
        return {}


def _read_streamlit_secret(key: str) -> str:
    """Safely reads a top-level key from st.secrets when running under Streamlit."""
    if "streamlit" not in sys.modules:
        return ""
    try:
        st = sys.modules["streamlit"]
        val = st.secrets.get(key, "")
        return str(val).strip() if val is not None else ""
    except Exception:
        return ""


def load_settings(frozen_path: Optional[Path] = None) -> Settings:
    """Loads Settings from config/frozen.json with environment variable overrides."""
    resolved = resolve_provider_config("llm")
    frozen = load_frozen_config(frozen_path)

    raw_weights = frozen.get("hybrid_weights", (0.45, 0.4, 0.15))
    if isinstance(raw_weights, (list, tuple)) and len(raw_weights) == 3:
        hybrid_weights = (float(raw_weights[0]), float(raw_weights[1]), float(raw_weights[2]))
    else:
        hybrid_weights = (0.45, 0.4, 0.15)

    env_rerank = os.getenv("RAG_RERANK", "").strip().lower()
    if env_rerank in ("1", "true", "yes", "on"):
        rerank = True
    elif env_rerank in ("0", "false", "no", "off"):
        rerank = False
    else:
        rerank = bool(frozen.get("rerank", False))

    valid_modes = {"hybrid", "dense", "bm25", "rrf"}
    frozen_mode = str(frozen.get("mode", "hybrid")).strip().lower()
    if frozen_mode not in valid_modes:
        frozen_mode = "hybrid"
    raw_mode = os.getenv("RAG_RETRIEVAL_MODE", frozen_mode).strip().lower()
    if raw_mode not in valid_modes:
        logger.warning(
            f"Invalid RAG_RETRIEVAL_MODE '{raw_mode}'; falling back to '{frozen_mode}'."
        )
        retrieval_mode = frozen_mode
    else:
        retrieval_mode = raw_mode

    env_demo = os.getenv("DEMO_MODE", "").strip().lower()
    if not env_demo:
        env_demo = _read_streamlit_secret("DEMO_MODE").lower()
    demo_mode = env_demo in ("1", "true", "yes", "on")

    max_upload_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10" if demo_mode else "25"))
    if demo_mode:
        rerank = False
        max_upload_mb = min(max_upload_mb, 10)

    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        llm_provider=resolved.provider,
        llm_model=resolved.model,
        openai_api_key=resolved.api_key,
        openai_base_url=resolved.base_url,
        chunk_size=int(os.getenv("CHUNK_SIZE", str(frozen.get("chunk_size", 800)))),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", str(frozen.get("chunk_overlap", 150)))),
        top_k=int(os.getenv("RAG_TOP_K", "4")),
        similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.2")),
        answerability_threshold=float(
            os.getenv("RAG_ANSWERABILITY_THRESHOLD", str(frozen.get("answerability_threshold", 0.65)))
        ),
        retrieval_mode=retrieval_mode,
        rerank=rerank,
        hybrid_weights=hybrid_weights,
        rrf_k=int(os.getenv("RAG_RRF_K", "60")),
        max_upload_size_mb=max_upload_mb,
        ocr_dpi=int(os.getenv("OCR_DPI", "130")),
        demo_mode=demo_mode,
    )


SETTINGS = load_settings()
