"""Tests for reproducible knowledge-base startup without live API calls."""

from types import SimpleNamespace

from ingestion.bootstrap import (
    OWASP_TOP10_2025_FILES,
    build_official_source_inputs,
    ensure_knowledge_base,
)


def test_bootstrap_manifest_contains_nist_and_16_owasp_files() -> None:
    inputs = build_official_source_inputs(
        timeout_seconds=1,
        downloader=lambda _url, _timeout: b"# Source",
    )

    assert len(inputs) == 17
    assert inputs[0].filename == "NIST_CSWP_29_CSF_2.0.pdf"
    assert len(OWASP_TOP10_2025_FILES) == 16
    assert all(input.source for input in inputs)


def test_existing_collection_is_never_reindexed() -> None:
    settings = SimpleNamespace(
        has_gemini_api_key=True,
        chunk_size=500,
        chunk_overlap=100,
    )
    store = SimpleNamespace(get_vector_count=lambda: 141)
    embedding = SimpleNamespace()

    report = ensure_knowledge_base(
        settings=settings,
        embedding_service=embedding,
        vector_store=store,
        enabled=True,
        timeout_seconds=1,
    )

    assert report.status == "preserved"
    assert report.vectors_stored == 0


def test_bootstrap_requires_api_key() -> None:
    settings = SimpleNamespace(
        has_gemini_api_key=False,
        chunk_size=500,
        chunk_overlap=100,
    )
    store = SimpleNamespace(get_vector_count=lambda: 0)

    report = ensure_knowledge_base(
        settings=settings,
        embedding_service=SimpleNamespace(),
        vector_store=store,
        enabled=True,
        timeout_seconds=1,
    )

    assert report.status == "missing_key"


def test_disabled_bootstrap_is_safe() -> None:
    report = ensure_knowledge_base(
        settings=SimpleNamespace(has_gemini_api_key=True),
        embedding_service=SimpleNamespace(),
        vector_store=SimpleNamespace(),
        enabled=False,
        timeout_seconds=1,
    )

    assert report.status == "disabled"
