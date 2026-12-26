"""Import-level checks for the Streamlit entry point."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock


def test_application_imports_without_running_streamlit() -> None:
    app = importlib.import_module("app")

    assert callable(app.main)


def test_document_library_page_renders_without_ingestion_errors() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("Document Library").run(timeout=30)

    assert not app.exception
    assert any("Document Library" in item.value for item in app.markdown)
    assert app.file_uploader


def test_retrieval_playground_page_imports_and_renders() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("Retrieval Playground").run(timeout=30)

    assert not app.exception
    assert any("Retrieval Playground" in item.value for item in app.markdown)


def test_ai_chat_page_imports_and_renders() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("AI Chat").run(timeout=30)

    assert not app.exception
    assert any("AI Chat" in item.value for item in app.markdown)
    assert app.radio


def test_dashboard_page_renders_actual_status_components() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert any(
        "Welcome to CyberVault RAG" in item.value
        for item in app.markdown
    )
    assert app.button


def test_settings_page_renders_without_api_key_exposure() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("Settings").run(timeout=30)

    assert not app.exception
    assert any("Settings" in item.value for item in app.markdown)
    rendered_text = " ".join(item.value for item in app.markdown)
    assert "your_gemini_api_key_here" not in rendered_text


def test_ai_chat_clear_conversation_clears_session_history() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("AI Chat").run(timeout=30)
    app.session_state["cv_chat_history"] = [
        {
            "role": "assistant",
            "mode": "Plain LLM",
            "question": "Old question",
            "plain_answer": "Old answer",
            "model": "test-model",
        }
    ]
    app.run(timeout=30)
    assert any("Old question" in item.value for item in app.markdown)

    clear_button = next(
        button for button in app.button if button.label == "Clear conversation"
    )
    clear_button.click().run(timeout=30)

    assert not app.exception
    assert app.session_state["cv_chat_history"] == []


def test_ai_chat_modes_render_without_submitting() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    for mode in ("RAG", "Plain LLM", "Compare"):
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        navigation = next(
            radio for radio in app.radio if radio.label == "Navigation"
        )
        navigation.set_value("AI Chat").run(timeout=30)
        response_mode = next(
            radio for radio in app.radio if radio.label == "Response mode"
        )
        response_mode.set_value(mode).run(timeout=30)

        assert not app.exception
        response_mode = next(
            radio for radio in app.radio if radio.label == "Response mode"
        )
        assert response_mode.value == mode


def test_verified_sources_render_in_an_expander_without_markdown_pages() -> None:
    from app import _render_source_list

    st = MagicMock()
    response = SimpleNamespace(
        source_references=(
            SimpleNamespace(
                number=1,
                filename="NIST_CSF.pdf",
                page_number=9,
            ),
            SimpleNamespace(
                number=2,
                filename="owasp.md",
                page_number=None,
            ),
        )
    )

    _render_source_list(st, response)

    st.expander.assert_called_once_with("Sources", expanded=True)
    assert [call.args[0] for call in st.markdown.call_args_list] == [
        "[1] **NIST_CSF.pdf** — Page 9",
        "[2] **owasp.md** — Document-level source",
    ]


def test_retrieved_context_expander_shows_chunk_source_and_text() -> None:
    from app import _render_retrieved_context

    st = MagicMock()
    response = SimpleNamespace(
        retrieved_chunks=(
            SimpleNamespace(
                rank=1,
                filename="owasp.md",
                page_number=None,
                chunk_id="chunk-example",
                cosine_distance=0.123456,
                text="Retrieved evidence.",
            ),
        )
    )

    _render_retrieved_context(st, response)

    st.expander.assert_called_once_with("Retrieved context", expanded=False)
    st.markdown.assert_called_once_with(
        "**Rank 1 · owasp.md · Document-level source**"
    )
    st.caption.assert_called_once_with(
        "Chunk ID: chunk-example · Cosine distance: 0.123456"
    )
    st.text.assert_called_once_with("Retrieved evidence.")


def test_historical_rag_sources_render_with_page_and_filename() -> None:
    from app import _render_historical_sources

    st = MagicMock()
    rag = {
        "source_references": [
            {
                "number": 1,
                "filename": "NIST <guide>.pdf",
                "page_number": 9,
            },
            {
                "number": 2,
                "filename": "owasp.md",
                "page_number": None,
            },
        ],
    }

    _render_historical_sources(st, rag)

    st.expander.assert_called_once_with("Sources", expanded=False)
    assert st.markdown.call_count == 2
    rendered = " ".join(call.args[0] for call in st.markdown.call_args_list)
    assert "NIST &lt;guide&gt;.pdf" in rendered
    assert "Page 9" in rendered
    assert "Document-level source" in rendered


def test_historical_retrieved_context_renders_saved_chunk_text() -> None:
    from app import _render_historical_context

    st = MagicMock()
    rag = {
        "retrieved_chunks": [
            {
                "rank": 1,
                "filename": "guide.md",
                "page_number": None,
                "chunk_id": "chunk-1",
                "cosine_distance": 0.123456,
                "text": "Saved evidence.",
            }
        ]
    }

    _render_historical_context(st, rag)

    st.expander.assert_called_once_with("Retrieved context", expanded=False)
    assert "guide.md" in st.markdown.call_args.args[0]
    assert "Chunk ID: chunk-1" in st.caption.call_args.args[0]
    assert "0.123456" in st.caption.call_args.args[0]
    st.text.assert_called_once_with("Saved evidence.")


def test_rag_history_payload_preserves_sources_and_retrieval() -> None:
    from app import _serialize_rag_history

    response = SimpleNamespace(
        answer="Grounded answer [1].",
        missing_context=False,
        generation_model="test-model",
        retrieval_duration_seconds=0.25,
        source_references=(
            SimpleNamespace(
                number=1,
                filename="guide.pdf",
                page_number=4,
                chunk_id="chunk-1",
                document_id="doc-1",
            ),
        ),
        retrieved_chunks=(
            SimpleNamespace(
                rank=1,
                filename="guide.pdf",
                page_number=4,
                chunk_id="chunk-1",
                document_id="doc-1",
                cosine_distance=0.2,
                text="Evidence.",
            ),
        ),
    )

    payload = _serialize_rag_history(response)

    assert payload["answer"] == "Grounded answer [1]."
    assert payload["source_references"][0]["filename"] == "guide.pdf"
    assert payload["source_references"][0]["page_number"] == 4
    assert payload["retrieved_chunks"][0]["chunk_id"] == "chunk-1"
    assert payload["retrieved_chunks"][0]["text"] == "Evidence."


def test_safe_ui_error_never_exposes_exception_details() -> None:
    from app import _safe_ui_error

    timeout = _safe_ui_error(
        "AI Chat",
        TimeoutError("private diagnostic with GEMINI_API_KEY"),
    )
    assert "timed out" in timeout
    assert "GEMINI_API_KEY" not in timeout
    assert "private diagnostic" not in timeout


def test_settings_page_displays_new_operational_settings() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("Settings").run(timeout=30)

    assert not app.exception
    rendered_text = " ".join(item.value for item in app.markdown)
    assert "gemini-embedding-001" in rendered_text
    assert "Embedding model" in rendered_text
    assert "Relevance threshold" in rendered_text
    assert "Gemini API timeout" in rendered_text


def test_bootstrap_status_renderer_displays_safe_counts_and_state() -> None:
    from app import _render_bootstrap_status

    st = MagicMock()
    columns = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
    st.columns.return_value = columns
    st.session_state = {
        "cv_bootstrap_status": {
            "enabled": True,
            "api_key_configured": True,
            "execution_state": "failed",
            "last_success": None,
            "failure_category": "source_download",
            "actionable_error": "Check network access, then retry.",
        }
    }
    settings = SimpleNamespace(
        knowledge_bootstrap_enabled=True,
        has_gemini_api_key=True,
        chroma_persist_directory=Path("/tmp/chroma"),
        chroma_collection_name="cybervault_documents",
    )

    _render_bootstrap_status(st, settings)

    metric_labels = [
        call.args[0]
        for column in columns
        for call in column.metric.call_args_list
    ]
    assert "Bootstrap" in metric_labels
    assert "Gemini API key" in metric_labels
    assert "Indexed documents" in metric_labels
    assert "Stored vectors" in metric_labels
    rendered = " ".join(
        str(call.args[0])
        for call in (st.caption.call_args_list + st.warning.call_args_list)
    )
    assert "source_download" in rendered
    assert "Check network access" in rendered
