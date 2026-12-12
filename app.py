"""Streamlit frontend for Private RAG Document Assistant."""

from pathlib import Path
from typing import Any

import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    RAGConfig,
    SUGGESTED_CHAT_MODELS,
)
from rag_pipeline import RAGPipeline
from src.embeddings import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    format_ollama_troubleshooting,
)
from src.text_splitter import validate_chunk_params


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """Initialize and cache the local RAGPipeline instance."""
    return RAGPipeline(config=RAGConfig())


def _init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = DEFAULT_TOP_K
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = DEFAULT_CHUNK_SIZE
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = DEFAULT_CHUNK_OVERLAP
    if "chat_model" not in st.session_state:
        st.session_state.chat_model = DEFAULT_CHAT_MODEL
    if "last_ingest_notices" not in st.session_state:
        st.session_state.last_ingest_notices = []


def _status_badge(status: str) -> str:
    """Return a readable status label with icon."""
    mapping = {
        "ingested": "✅ Ingested",
        "duplicate_skipped": "⏭️ Duplicate Skipped",
        "scanned_no_text": "🖼️ Scanned (Needs OCR)",
        "password_protected": "🔒 Password Protected",
        "corrupted": "⚠️ Corrupted PDF",
        "empty": "⚠️ Empty PDF",
        "missing": "❌ Missing",
        "error": "❌ Error",
    }
    return mapping.get(status, status)


def _render_citations_and_sources(message: dict[str, Any]) -> None:
    """Render citations and expandable retrieved excerpts under an assistant message."""
    citations = message.get("citations") or []
    retrieved_chunks = message.get("retrieved_chunks") or []
    is_refusal = message.get("is_refusal", False)

    if citations and not is_refusal:
        citation_labels = ", ".join(
            f"**{c['source']}** (p. {c['page']})" for c in citations
        )
        st.markdown(f"**Sources:** {citation_labels}")
    elif not retrieved_chunks:
        st.caption("No relevant document sources were retrieved.")
    elif is_refusal:
        st.caption("No supporting answer was found in the retrieved excerpts.")

    if retrieved_chunks:
        with st.expander(f"View Retrieved Excerpts ({len(retrieved_chunks)})", expanded=False):
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                st.markdown(
                    f"**Excerpt {idx}** — `{chunk['source']}` | Page **{chunk['page']}** "
                    f"| Chunk ID: `{chunk['chunk_id']}` | Distance: `{chunk['score']:.4f}`"
                )
                st.text(chunk["content"])
                if idx < len(retrieved_chunks):
                    st.divider()


def _render_sidebar(pipeline: RAGPipeline) -> None:
    """Render sidebar controls: Ollama health, settings, PDF upload, and document library."""
    with st.sidebar:
        st.header("System & Settings")

        # 1. Ollama Status Check
        selected_model = st.session_state.chat_model
        health = pipeline.health_check(chat_model=selected_model)

        col_status, col_refresh = st.columns([3, 1])
        with col_status:
            if health.is_ready:
                st.success("Ollama Online & Models Ready")
            elif health.service_running:
                st.warning("Ollama Running (Missing Model)")
            else:
                st.error("Ollama Offline / Unreachable")
        with col_refresh:
            if st.button("↻", help="Refresh Ollama status"):
                st.rerun()

        if not health.is_ready:
            with st.expander("Setup / Troubleshooting", expanded=True):
                st.markdown(health.error_message)
                st.markdown(format_ollama_troubleshooting(health))

        # 2. Model & RAG Settings
        st.subheader("RAG Parameters")
        installed_chat_candidates = [
            m for m in health.available_models if "embed" not in m.lower()
        ]
        model_options = list(dict.fromkeys([*installed_chat_candidates, *SUGGESTED_CHAT_MODELS]))
        if st.session_state.chat_model not in model_options:
            model_options.insert(0, st.session_state.chat_model)

        st.session_state.chat_model = st.selectbox(
            "Chat Model (Ollama)",
            options=model_options,
            index=model_options.index(st.session_state.chat_model),
            help="Local Ollama LLM used to generate grounded answers.",
        )

        st.session_state.top_k = st.slider(
            "Retrieved Chunks (top_k)",
            min_value=1,
            max_value=10,
            value=int(st.session_state.top_k),
            help="Number of most similar chunks retrieved per question.",
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            chunk_size = st.number_input(
                "Chunk Size",
                min_value=200,
                max_value=4000,
                value=int(st.session_state.chunk_size),
                step=100,
                help="Characters per chunk when ingesting new PDFs.",
            )
        with col_c2:
            max_overlap = max(0, int(chunk_size) - 50)
            default_overlap = min(int(st.session_state.chunk_overlap), max_overlap)
            chunk_overlap = st.number_input(
                "Chunk Overlap",
                min_value=0,
                max_value=max_overlap,
                value=default_overlap,
                step=50,
                help="Overlapping characters between consecutive chunks.",
            )
        st.session_state.chunk_size = int(chunk_size)
        st.session_state.chunk_overlap = int(chunk_overlap)

        st.divider()

        # 3. Document Upload & Ingestion
        st.header("Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more text-based PDF files. Files stay 100% local.",
        )

        if st.button(
            "Ingest Uploaded PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            try:
                validate_chunk_params(st.session_state.chunk_size, st.session_state.chunk_overlap)
                notices: list[tuple[str, str]] = []
                with st.spinner("Extracting text, chunking, and embedding locally..."):
                    for uploaded in uploaded_files:
                        record = pipeline.ingest_uploaded_file(
                            filename=uploaded.name,
                            data=uploaded.getvalue(),
                            chunk_size=st.session_state.chunk_size,
                            chunk_overlap=st.session_state.chunk_overlap,
                            save_to_docs=True,
                        )
                        level = (
                            "success"
                            if record.status == "ingested"
                            else ("info" if record.status == "duplicate_skipped" else "warning")
                        )
                        notices.append((level, f"{record.filename}: {record.message}"))
                st.session_state.last_ingest_notices = notices
                st.rerun()
            except (OllamaConnectionError, OllamaModelNotFoundError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected ingestion error: {exc}")

        if st.button(
            "Sync Local docs/ Folder",
            use_container_width=True,
            help=f"Scan {Path(pipeline.config.docs_dir).name}/ for new or updated PDFs.",
        ):
            try:
                validate_chunk_params(st.session_state.chunk_size, st.session_state.chunk_overlap)
                with st.spinner("Scanning and ingesting PDFs from docs/..."):
                    records = pipeline.ingest_directory(
                        chunk_size=st.session_state.chunk_size,
                        chunk_overlap=st.session_state.chunk_overlap,
                    )
                if not records:
                    st.session_state.last_ingest_notices = [
                        ("info", "No PDF files found in the local docs/ folder.")
                    ]
                else:
                    notices = []
                    for rec in records:
                        level = (
                            "success"
                            if rec.status == "ingested"
                            else ("info" if rec.status == "duplicate_skipped" else "warning")
                        )
                        notices.append((level, f"{rec.filename}: {rec.message}"))
                    st.session_state.last_ingest_notices = notices
                st.rerun()
            except (OllamaConnectionError, OllamaModelNotFoundError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Failed to sync docs/ folder: {exc}")

        if st.session_state.last_ingest_notices:
            for level, msg in st.session_state.last_ingest_notices:
                if level == "success":
                    st.success(msg)
                elif level == "info":
                    st.info(msg)
                else:
                    st.warning(msg)

        st.divider()

        # 4. Document Library & Removal
        docs = pipeline.list_documents()
        total_chunks = pipeline.get_total_chunks()
        st.header(f"Document Library ({len(docs)})")
        st.caption(f"Total indexed chunks in ChromaDB: **{total_chunks}**")

        if not docs:
            st.info("No documents tracked yet. Upload PDFs above or place them in `docs/`.")
        else:
            for doc in docs:
                with st.container(border=True):
                    st.markdown(f"**{doc.filename}**")
                    st.caption(
                        f"{_status_badge(doc.status)} • Pages: {doc.page_count} • Chunks: {doc.chunk_count}"
                    )
                    if doc.status != "ingested" and doc.message:
                        st.caption(doc.message)
                    if st.button(
                        "Remove",
                        key=f"remove_{doc.document_id}",
                        use_container_width=True,
                        help=f"Remove '{doc.filename}' and its vectors from ChromaDB.",
                    ):
                        try:
                            pipeline.remove_document(doc.document_id, delete_local_file=False)
                            st.session_state.last_ingest_notices = [
                                ("info", f"Removed '{doc.filename}' from the vector index.")
                            ]
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not remove '{doc.filename}': {exc}")

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def main() -> None:
    """Render the main Streamlit application."""
    _init_session_state()
    pipeline = get_pipeline()
    _render_sidebar(pipeline)

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    if pipeline.get_total_chunks() == 0:
        st.info(
            "Welcome! To get started, upload one or more PDF files in the sidebar "
            "(or place PDFs in `docs/` and click **Sync Local docs/ Folder**)."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("error"):
                    st.error(msg["error"])
                else:
                    _render_citations_and_sources(msg)

    if prompt := st.chat_input("Ask a question about your uploaded documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating local answer..."):
                try:
                    response = pipeline.ask(
                        question=prompt,
                        top_k=st.session_state.top_k,
                        chat_model=st.session_state.chat_model,
                    )
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": response.answer,
                        "citations": [
                            {"source": c.source, "page": c.page}
                            for c in response.citations
                        ],
                        "retrieved_chunks": [
                            {
                                "content": ch.content,
                                "source": ch.source,
                                "page": ch.page,
                                "document_id": ch.document_id,
                                "chunk_id": ch.chunk_id,
                                "score": ch.score,
                            }
                            for ch in response.retrieved_chunks
                        ],
                        "is_refusal": response.is_refusal,
                        "model_used": response.model_used,
                        "error": "",
                    }
                    st.markdown(assistant_msg["content"])
                    _render_citations_and_sources(assistant_msg)
                except (OllamaConnectionError, OllamaModelNotFoundError) as exc:
                    error_text = str(exc)
                    assistant_msg = {
                        "role": "assistant",
                        "content": "Unable to reach the local Ollama model.",
                        "citations": [],
                        "retrieved_chunks": [],
                        "is_refusal": False,
                        "model_used": st.session_state.chat_model,
                        "error": error_text,
                    }
                    st.markdown(assistant_msg["content"])
                    st.error(error_text)
                except Exception as exc:
                    error_text = f"An error occurred while answering your question: {exc}"
                    assistant_msg = {
                        "role": "assistant",
                        "content": "Sorry, something went wrong.",
                        "citations": [],
                        "retrieved_chunks": [],
                        "is_refusal": False,
                        "model_used": st.session_state.chat_model,
                        "error": error_text,
                    }
                    st.markdown(assistant_msg["content"])
                    st.error(error_text)

        st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()

