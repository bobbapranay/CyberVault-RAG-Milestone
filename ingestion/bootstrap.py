"""Reproducible official-source bootstrap for ephemeral deployments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from urllib.request import urlopen

from core.embedding_service import EmbeddingService
from ingestion.document_loader import generate_document_id
from ingestion.indexing_pipeline import index_processed_documents
from ingestion.models import DocumentInput
from ingestion.processor import ingest_documents
from vectorstore.chroma_store import ChromaStore

NIST_CSWP_URL = (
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


def build_official_source_inputs(
    *,
    timeout_seconds: int,
    downloader: Callable[[str, int], bytes] = None,
) -> tuple[DocumentInput, ...]:
    """Download and label the documented official NIST and OWASP sources."""
    download = downloader or _download_bytes
    inputs = [
        DocumentInput(
            filename="NIST_CSWP_29_CSF_2.0.pdf",
            content=download(NIST_CSWP_URL, timeout_seconds),
            source=NIST_CSWP_URL,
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
    with urlopen(url, timeout=timeout_seconds) as response:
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
        )
    try:
        if vector_store.get_vector_count() > 0:
            return KnowledgeBootstrapReport(
                status="preserved",
                message="The existing indexed collection was preserved.",
            )
    except Exception:
        return KnowledgeBootstrapReport(
            status="unavailable",
            message="The persistent vector database is unavailable.",
        )

    try:
        inputs = build_official_source_inputs(
            timeout_seconds=timeout_seconds,
            downloader=downloader,
        )
        processed = ingest_documents(
            inputs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        report = index_processed_documents(
            processed,
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
        if report.vectors_stored == 0:
            return KnowledgeBootstrapReport(
                status="failed",
                message="No knowledge-base vectors could be stored.",
            )
        return KnowledgeBootstrapReport(
            status="bootstrapped",
            documents_processed=report.documents_processed,
            vectors_stored=report.vectors_stored,
            message="The official knowledge base was indexed.",
        )
    except Exception:
        return KnowledgeBootstrapReport(
            status="failed",
            message="Knowledge-base bootstrap could not be completed.",
        )
