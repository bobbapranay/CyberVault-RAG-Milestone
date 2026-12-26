"""Read-only health and readiness tests."""

from pathlib import Path

from config import Settings
from core.health import get_health_status


def test_health_status_reports_actual_store(tmp_path: Path) -> None:
    settings = Settings(
        gemini_api_key=None,
        embedding_model="embedding-model",
        generation_model="generation-model",
        chroma_persist_directory=tmp_path / "chroma",
        chroma_collection_name="cybervault_documents",
        chunk_size=500,
        chunk_overlap=100,
        retrieval_top_k=5,
    )

    status = get_health_status(settings)

    assert status.ready is True
    assert status.chroma_connected is True
    assert status.indexed_documents == 0
    assert status.stored_vectors == 0
    assert status.api_key_configured is False
