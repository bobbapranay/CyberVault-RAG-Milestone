"""Application configuration and validation."""

from __future__ import annotations

import os
import re
import math
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent


class ConfigurationError(ValueError):
    """Raised when an application setting has an invalid value."""


@dataclass(frozen=True)
class Settings:
    """Validated application settings.

    The Gemini API key is optional so the dashboard can start before a user
    configures their credentials.
    """

    gemini_api_key: str | None
    embedding_model: str
    generation_model: str
    chroma_persist_directory: Path
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    embedding_batch_size: int = 32
    embedding_dimension: int = 3072
    retrieval_max_top_k: int = 20
    retrieval_min_distance: float | None = 0.30
    generation_temperature: float = 0.2
    generation_max_output_tokens: int = 1024
    rag_context_limit: int = 12000
    gemini_api_timeout_ms: int = 30000
    knowledge_bootstrap_enabled: bool = False
    bootstrap_timeout_seconds: int = 30
    max_upload_size_mb: int = 50

    @property
    def has_gemini_api_key(self) -> bool:
        """Return whether a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key)


def _read_integer(name: str, default: int) -> int:
    """Read an integer environment variable or raise a safe error."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc


def _read_optional_float(name: str, default: float | None) -> float | None:
    """Read an optional finite float setting; blank or 'off' disables it."""
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    if not value or value.casefold() in {"off", "none", "disabled"}:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number or disabled.") from exc


def _read_float(name: str, default: float) -> float:
    """Read a float environment variable or raise a safe error."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc


def validate_config(settings: Settings) -> None:
    """Validate model, storage, and retrieval settings."""
    if not settings.embedding_model.strip():
        raise ConfigurationError("GEMINI_EMBEDDING_MODEL must not be empty.")
    if not settings.generation_model.strip():
        raise ConfigurationError("GEMINI_GENERATION_MODEL must not be empty.")
    if not str(settings.chroma_persist_directory).strip():
        raise ConfigurationError("CHROMA_PERSIST_DIRECTORY must not be empty.")

    collection_name = settings.chroma_collection_name
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]", collection_name)
        or ".." in collection_name
    ):
        raise ConfigurationError(
            "CHROMA_COLLECTION_NAME must be 3–63 characters, start and end "
            "with a letter or number, and contain only letters, numbers, "
            "dots, underscores, or hyphens."
        )
    if settings.chunk_size <= 0:
        raise ConfigurationError("CHUNK_SIZE must be greater than zero.")
    if settings.chunk_overlap < 0 or settings.chunk_overlap >= settings.chunk_size:
        raise ConfigurationError(
            "CHUNK_OVERLAP must be zero or greater and smaller than CHUNK_SIZE."
        )
    if settings.retrieval_top_k <= 0:
        raise ConfigurationError("RETRIEVAL_TOP_K must be greater than zero.")
    if not 1 <= settings.embedding_batch_size <= 100:
        raise ConfigurationError(
            "EMBEDDING_BATCH_SIZE must be between 1 and 100."
        )
    if settings.embedding_dimension <= 0:
        raise ConfigurationError("EMBEDDING_DIMENSION must be greater than zero.")
    if settings.retrieval_max_top_k <= 0:
        raise ConfigurationError("RETRIEVAL_MAX_TOP_K must be greater than zero.")
    if settings.retrieval_top_k > settings.retrieval_max_top_k:
        raise ConfigurationError(
            "RETRIEVAL_TOP_K must not exceed RETRIEVAL_MAX_TOP_K."
        )
    if settings.retrieval_min_distance is not None:
        if not math.isfinite(settings.retrieval_min_distance):
            raise ConfigurationError(
                "RETRIEVAL_MIN_DISTANCE must be a finite number or disabled."
            )
        if not 0.0 <= settings.retrieval_min_distance <= 2.0:
            raise ConfigurationError(
                "RETRIEVAL_MIN_DISTANCE must be between 0.0 and 2.0."
            )
    if not 0.0 <= settings.generation_temperature <= 2.0:
        raise ConfigurationError(
            "GENERATION_TEMPERATURE must be between 0.0 and 2.0."
        )
    if settings.generation_max_output_tokens <= 0:
        raise ConfigurationError(
            "GENERATION_MAX_OUTPUT_TOKENS must be greater than zero."
        )
    if settings.rag_context_limit <= 0:
        raise ConfigurationError("RAG_CONTEXT_LIMIT must be greater than zero.")
    if not 1000 <= settings.gemini_api_timeout_ms <= 300000:
        raise ConfigurationError(
            "GEMINI_API_TIMEOUT_MS must be between 1000 and 300000."
        )
    if not 1 <= settings.bootstrap_timeout_seconds <= 300:
        raise ConfigurationError(
            "BOOTSTRAP_TIMEOUT_SECONDS must be between 1 and 300."
        )
    if not 1 <= settings.max_upload_size_mb <= 500:
        raise ConfigurationError(
            "MAX_UPLOAD_SIZE_MB must be between 1 and 500."
        )


def _read_boolean(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(
        f"{name} must be true/false or a recognized on/off value."
    )


SUPPORTED_CONFIG_NAMES = frozenset(
    {
        "GEMINI_API_KEY",
        "GEMINI_EMBEDDING_MODEL",
        "GEMINI_GENERATION_MODEL",
        "CHROMA_PERSIST_DIRECTORY",
        "CHROMA_COLLECTION_NAME",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RETRIEVAL_TOP_K",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_DIMENSION",
        "RETRIEVAL_MAX_TOP_K",
        "RETRIEVAL_MIN_DISTANCE",
        "GENERATION_TEMPERATURE",
        "GENERATION_MAX_OUTPUT_TOKENS",
        "RAG_CONTEXT_LIMIT",
        "GEMINI_API_TIMEOUT_MS",
        "KNOWLEDGE_BOOTSTRAP_ENABLED",
        "BOOTSTRAP_TIMEOUT_SECONDS",
        "MAX_UPLOAD_SIZE_MB",
    }
)

_STREAMLIT_SECRET_ENV_VALUES: dict[str, str] = {}


def _flatten_secret_mapping(
    secrets: Mapping[str, object],
    *,
    prefix: str = "",
) -> dict[str, object]:
    """Flatten Streamlit secret sections into supported environment names."""
    flattened: dict[str, object] = {}
    for key, value in secrets.items():
        name = str(key).upper()
        full_name = f"{prefix}_{name}" if prefix else name
        if isinstance(value, Mapping):
            flattened.update(
                _flatten_secret_mapping(value, prefix=full_name)
            )
        else:
            flattened[name] = value
            flattened[full_name] = value
    return flattened


def load_streamlit_secrets(
    *,
    st: object | None = None,
) -> dict[str, object]:
    """Read Streamlit secrets without exposing secret values."""
    if st is None:
        try:
            import streamlit as streamlit_module
            st = streamlit_module
        except ImportError:
            return {}
    try:
        raw_secrets = getattr(st, "secrets", {})
        if hasattr(raw_secrets, "to_dict"):
            raw_secrets = raw_secrets.to_dict()
        if not isinstance(raw_secrets, Mapping):
            return {}
        return _flatten_secret_mapping(raw_secrets)
    except Exception:
        return {}


def apply_streamlit_secrets(secrets: Mapping[str, object] | None) -> None:
    """Fill missing environment variables from safely named Streamlit secrets."""
    global _STREAMLIT_SECRET_ENV_VALUES
    for name, injected_value in _STREAMLIT_SECRET_ENV_VALUES.items():
        if os.getenv(name) == injected_value:
            os.environ.pop(name, None)
    _STREAMLIT_SECRET_ENV_VALUES = {}
    if not secrets:
        return
    for name in SUPPORTED_CONFIG_NAMES:
        if os.getenv(name) is not None:
            continue
        value = secrets.get(name)
        if value is None:
            continue
        if isinstance(value, bool):
            os.environ[name] = "true" if value else "false"
        else:
            os.environ[name] = str(value).strip()
        _STREAMLIT_SECRET_ENV_VALUES[name] = os.environ[name]


def load_settings(
    *,
    secrets: Mapping[str, object] | None = None,
) -> Settings:
    """Load settings from the project's .env file and process environment."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ConfigurationError(
            "python-dotenv is not installed. Install project dependencies "
            "with `pip install -r requirements.txt`."
        ) from exc

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    apply_streamlit_secrets(secrets)

    persist_directory = os.getenv(
        "CHROMA_PERSIST_DIRECTORY",
        str(PROJECT_ROOT / "data" / "chroma"),
    ).strip()
    if not persist_directory:
        raise ConfigurationError("CHROMA_PERSIST_DIRECTORY must not be empty.")
    persist_path = Path(persist_directory).expanduser()
    if not persist_path.is_absolute():
        persist_path = PROJECT_ROOT / persist_path
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or None

    settings = Settings(
        gemini_api_key=api_key,
        embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip(),
        generation_model=os.getenv(
            "GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite"
        ).strip(),
        chroma_persist_directory=persist_path,
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "cybervault_documents"
        ).strip(),
        chunk_size=_read_integer("CHUNK_SIZE", 500),
        chunk_overlap=_read_integer("CHUNK_OVERLAP", 100),
        retrieval_top_k=_read_integer("RETRIEVAL_TOP_K", 5),
        embedding_batch_size=_read_integer("EMBEDDING_BATCH_SIZE", 32),
        embedding_dimension=_read_integer("EMBEDDING_DIMENSION", 3072),
        retrieval_max_top_k=_read_integer("RETRIEVAL_MAX_TOP_K", 20),
        retrieval_min_distance=_read_optional_float(
            "RETRIEVAL_MIN_DISTANCE",
            0.30,
        ),
        generation_temperature=_read_float("GENERATION_TEMPERATURE", 0.2),
        generation_max_output_tokens=_read_integer(
            "GENERATION_MAX_OUTPUT_TOKENS",
            1024,
        ),
        rag_context_limit=_read_integer("RAG_CONTEXT_LIMIT", 12000),
        gemini_api_timeout_ms=_read_integer(
            "GEMINI_API_TIMEOUT_MS",
            30000,
        ),
        knowledge_bootstrap_enabled=_read_boolean(
            "KNOWLEDGE_BOOTSTRAP_ENABLED",
            False,
        ),
        bootstrap_timeout_seconds=_read_integer(
            "BOOTSTRAP_TIMEOUT_SECONDS",
            30,
        ),
        max_upload_size_mb=_read_integer(
            "MAX_UPLOAD_SIZE_MB",
            50,
        ),
    )
    validate_config(settings)
    return settings
