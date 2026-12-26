"""Read-only startup and readiness checks."""

from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from vectorstore.chroma_store import ChromaStore, VectorStoreError


@dataclass(frozen=True)
class HealthStatus:
    """Serializable application health state with no credential content."""

    ready: bool
    chroma_connected: bool
    indexed_documents: int
    stored_vectors: int
    api_key_configured: bool
    message: str


def get_health_status(
    settings: Settings,
    *,
    store: ChromaStore | None = None,
) -> HealthStatus:
    """Inspect configuration and persistence without making Gemini requests."""
    if store is None:
        try:
            store = ChromaStore(settings)
        except VectorStoreError:
            return HealthStatus(
                ready=False,
                chroma_connected=False,
                indexed_documents=0,
                stored_vectors=0,
                api_key_configured=settings.has_gemini_api_key,
                message="The vector database is unavailable.",
            )

    try:
        status = store.get_status()
    except VectorStoreError:
        return HealthStatus(
            ready=False,
            chroma_connected=False,
            indexed_documents=0,
            stored_vectors=0,
            api_key_configured=settings.has_gemini_api_key,
            message="The vector database is not responding.",
        )

    return HealthStatus(
        ready=status.connected,
        chroma_connected=status.connected,
        indexed_documents=status.document_count,
        stored_vectors=status.vector_count,
        api_key_configured=settings.has_gemini_api_key,
        message=(
            "Application storage is ready."
            if status.connected
            else "The vector database is unavailable."
        ),
    )
