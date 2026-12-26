# Production deployment

## Recommended platform

Use **Streamlit Community Cloud** for the public milestone deployment.

It provides:

- A public HTTPS Streamlit URL.
- Secure environment/secret configuration.
- Simple GitHub-based deployment.
- Python requirements and Streamlit startup support.
- HTTPS and Streamlit health endpoint support.

Community Cloud does not provide a guaranteed persistent local filesystem for
the existing ChromaDB directory. The application therefore uses a safe bootstrap
mode when a deployed collection is empty.

## Knowledge-base bootstrap

The repository does not include `data/documents/` or `data/chroma/`.

When `KNOWLEDGE_BOOTSTRAP_ENABLED=true` and `GEMINI_API_KEY` is configured,
startup downloads the documented official NIST and OWASP source files,
processes them with the existing ingestion pipeline, and creates the collection
in the configured persistent directory.

Bootstrap:

- Is skipped when the collection already contains vectors.
- Never re-embeds or deletes an existing collection.
- Requires `GEMINI_API_KEY`.
- Uses `gemini-embedding-001` and the configured 3072 dimensions.
- Uses `BOOTSTRAP_TIMEOUT_SECONDS` for source downloads.
- Must not be enabled without a secret-manager Gemini key.

For this milestone, an ephemeral filesystem is acceptable only because startup
bootstrap is reproducible. A paid persistent disk is recommended for faster
restart, stable local state, and reduced embedding/API usage.

## Required Streamlit secrets

Configure secrets in the hosting platform:

```text
GEMINI_API_KEY=<hosting-platform-secret>
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
CHROMA_PERSIST_DIRECTORY=data/chroma
CHROMA_COLLECTION_NAME=cybervault_documents
KNOWLEDGE_BOOTSTRAP_ENABLED=true
EMBEDDING_DIMENSION=3072
GEMINI_API_TIMEOUT_MS=30000
RETRIEVAL_MIN_DISTANCE=0.30
```

Do not place real credentials in `.env.example`, README examples, source code,
or committed files.

## Backup and recovery

Local backup:

1. Stop application writes.
2. Copy `data/chroma/` to a timestamped external backup location.
3. Record the collection name and embedding model/dimension.
4. Restore by replacing `data/chroma/` before startup.

Recovery:

- Restore an existing 3072-dimensional collection and keep the same
  `gemini-embedding-001` embedding model.
- If restoration is unavailable, enable bootstrap and allow it to rebuild from
  the official publisher sources.
- Never mix vectors created with a different embedding model or dimension.

## Startup and health

Streamlit startup command:

```text
streamlit run app.py
```

Streamlit health endpoint:

```text
/_stcore/health
```

The application also provides an internal read-only health status in
`core/health.py`.
