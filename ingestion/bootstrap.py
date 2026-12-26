"""Reproducible official-source bootstrap for ephemeral deployments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from urllib.request import Request, urlopen

from core.embedding_service import EmbeddingService
from ingestion.indexing_pipeline import index_processed_documents
from ingestion.models import DocumentInput
from ingestion.processor import ingest_documents
from vectorstore.chroma_store import ChromaStore

NIST_CSWP_URL = (
    "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"
)
NIST_CSWP_FALLBACK_URL = (
    "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957258"
)

OWASP_TOP10_2025_FILES = (
    "0x00_2025-Introduction.md",
    "0x01_2025-About_OWASP.md",
    "0x02_2025-What_are_Application_Security_Risks.md",
    "0x03_2025-Establishing_a_Modern_Application_Security_Program.md",
    "A01_2025-Broken_Access_Control.md",
    "A02_2025-Security_Misconfiguration.md",
    "A03_2025-Software_Supply_Chain_Failures.md",
    "A04_2025-Cryptographic_Failures.md",
    "A05_2025-Injection.md",
    "A06_2025-Insecure_Design.md",
    "A07_2025-Authentication_Failures.md",
    "A08_2025-Software_or_Data_Integrity_Failures.md",
    "A09_2025-Security_Logging_and_Alerting_Failures.md",
    "A10_2025-Mishandling_of_Exceptional_Conditions.md",
    "index.md",
    "X01_2025-Next_Steps.md",
)


@dataclass(frozen=True)
class KnowledgeBootstrapReport:
    """Safe, non-sensitive result of a knowledge-base bootstrap attempt."""

    status: str
    documents_processed: int = 0
    vectors_stored: int = 0
    message: str = ""
    failure_category: str | None = None
    actionable_error: str | None = None
    embedding_dimension: int | None = None


def build_official_source_inputs(
    *,
    timeout_seconds: int,
    downloader: Callable[[str, int], bytes] = None,
) -> tuple[DocumentInput, ...]:
    """Download and label the documented official NIST and OWASP sources."""
    download = downloader or _download_bytes
    try:
        nist_content = download(NIST_CSWP_URL, timeout_seconds)
        nist_source = NIST_CSWP_URL
    except Exception:
        nist_content = download(NIST_CSWP_FALLBACK_URL, timeout_seconds)
        nist_source = NIST_CSWP_FALLBACK_URL
    inputs = [
        DocumentInput(
            filename="NIST_CSWP_29_CSF_2.0.pdf",
            content=nist_content,
            source=nist_source,
        )
    ]
    for filename in OWASP_TOP10_2025_FILES:
        url = (
            "https://raw.githubusercontent.com/OWASP/Top10/master/"
            f"2025/docs/en/{filename}"
        )
        inputs.append(
            DocumentInput(
                filename=filename,
                content=download(url, timeout_seconds),
                source=url,
            )
        )
    return tuple(inputs)


def _download_bytes(url: str, timeout_seconds: int) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": "CyberVault-RAG-Bootstrap/1.0",
            "Accept": "*/*",
        },
    )
    with urlopen(request, timeout=timeout_seconds) as response:
        return response.read()


def ensure_knowledge_base(
    *,
    settings,
    embedding_service: EmbeddingService,
    vector_store: ChromaStore,
    enabled: bool,
    timeout_seconds: int,
    downloader: Callable[[str, int], bytes] = None,
) -> KnowledgeBootstrapReport:
    """Preserve existing vectors and bootstrap only an empty collection."""
    if not enabled:
        return KnowledgeBootstrapReport(
            status="disabled",
            message="Knowledge-base bootstrap is disabled.",
        )
    if not settings.has_gemini_api_key:
        return KnowledgeBootstrapReport(
            status="missing_key",
            message="A Gemini API key is required for first-time indexing.",
            failure_category="missing_key",
            actionable_error=(
                "Configure GEMINI_API_KEY in Streamlit secrets or the local "
                "environment, then restart or retry bootstrap."
            ),
        )
    try:
        if vector_store.get_vector_count() > 0:
            return KnowledgeBootstrapReport(
                status="preserved",
                message="The existing indexed collection was preserved.",
                embedding_dimension=getattr(settings, "embedding_dimension", 3072),
            )
    except Exception:
        return KnowledgeBootstrapReport(
            status="unavailable",
            message="The persistent vector database is unavailable.",
            failure_category="storage_unavailable",
            actionable_error=(
                "Check CHROMA_PERSIST_DIRECTORY permissions and storage "
                "availability, then retry."
            ),
        )

    try:
        inputs = build_official_source_inputs(
            timeout_seconds=timeout_seconds,
            downloader=downloader,
        )
    except Exception:
        return KnowledgeBootstrapReport(
            status="failed",
            message="Official knowledge sources could not be downloaded.",
            failure_category="source_download",
            actionable_error=(
                "Verify network access to the official NIST and OWASP URLs, "
                "then retry bootstrap."
            ),
        )

    try:
        processed = ingest_documents(
            inputs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except Exception:
        return KnowledgeBootstrapReport(
            status="failed",
            message="Official knowledge sources could not be ingested.",
            failure_category="ingestion",
            actionable_error=(
                "Review source availability and document format support, "
                "then retry bootstrap."
            ),
        )

    try:
        report = index_processed_documents(
            processed,
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
    except Exception:
        return KnowledgeBootstrapReport(
            status="failed",
            message="Gemini embeddings or vector indexing could not be completed.",
            failure_category="embedding_or_storage",
            actionable_error=(
                "Check the Gemini API key, model availability, timeout, and "
                "ChromaDB storage, then retry bootstrap."
            ),
        )

    if report.vectors_stored == 0:
        return KnowledgeBootstrapReport(
            status="failed",
            message="No knowledge-base vectors could be stored.",
            failure_category=(
                "embedding" if report.embeddings_created == 0 else "storage"
            ),
            actionable_error=(
                "Check Gemini embedding availability and ChromaDB storage, "
                "then retry bootstrap."
            ),
        )
    return KnowledgeBootstrapReport(
        status="bootstrapped",
        documents_processed=report.documents_processed,
        vectors_stored=report.vectors_stored,
        message="The official knowledge base was indexed.",
        embedding_dimension=getattr(settings, "embedding_dimension", 3072),
    )
