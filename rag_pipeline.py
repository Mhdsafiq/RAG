"""Main RAG pipeline orchestrating ingestion, retrieval, and grounded generation."""

from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from config import REFUSAL_MESSAGE, RAGConfig
from src.answer_generator import AnswerGenerator, is_refusal_response
from src.document_manager import DocumentManager, DocumentRecord
from src.embeddings import (
    OllamaHealthStatus,
    check_ollama_health,
    ensure_model_available,
    get_embeddings_client,
)
from src.retriever import DocumentRetriever, RetrievedChunk, SourceCitation
from src.vector_store import VectorStoreManager


@dataclass
class RAGResponse:
    """Structured output returned for a user question."""

    question: str
    answer: str
    citations: list[SourceCitation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    is_refusal: bool = False
    model_used: str = ""
    error: str = ""


class RAGPipeline:
    """End-to-end local Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        embedding_function: Embeddings | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.config.ensure_directories()

        self._uses_live_embeddings = embedding_function is None
        self._uses_live_llm = llm is None

        self.embeddings: Embeddings = embedding_function or get_embeddings_client(
            model=self.config.embedding_model,
            base_url=self.config.ollama_base_url,
        )
        self.vector_store = VectorStoreManager(
            embedding_function=self.embeddings,
            persist_directory=self.config.chroma_dir,
            collection_name=self.config.collection_name,
        )
        self.document_manager = DocumentManager(
            vector_store=self.vector_store,
            docs_dir=self.config.docs_dir,
            manifest_file=self.config.manifest_file,
        )
        self.retriever = DocumentRetriever(
            vector_store=self.vector_store,
            top_k=self.config.top_k,
        )
        self.answer_generator = AnswerGenerator(
            model_name=self.config.chat_model,
            base_url=self.config.ollama_base_url,
            temperature=self.config.temperature,
            llm=llm,
        )

    def health_check(self, chat_model: str | None = None) -> OllamaHealthStatus:
        """Check whether Ollama is running and required models are available."""
        target_chat = chat_model or self.config.chat_model
        return check_ollama_health(
            base_url=self.config.ollama_base_url,
            required_models=[target_chat, self.config.embedding_model],
        )

    def _ensure_embedding_ready(self) -> None:
        """Verify embedding model availability before hitting Ollama embeddings."""
        if self._uses_live_embeddings:
            ensure_model_available(
                model_name=self.config.embedding_model,
                base_url=self.config.ollama_base_url,
            )

    def _ensure_chat_ready(self, chat_model: str | None = None) -> None:
        """Verify chat model availability before invoking ChatOllama."""
        if self._uses_live_llm:
            ensure_model_available(
                model_name=chat_model or self.config.chat_model,
                base_url=self.config.ollama_base_url,
            )

    def ingest_file(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        force: bool = False,
    ) -> DocumentRecord:
        """Ingest a single PDF file from disk."""
        self._ensure_embedding_ready()
        return self.document_manager.ingest_file(
            file_path=file_path,
            chunk_size=chunk_size if chunk_size is not None else self.config.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap,
            force=force,
        )

    def ingest_uploaded_file(
        self,
        filename: str,
        data: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        save_to_docs: bool = True,
        force: bool = False,
    ) -> DocumentRecord:
        """Ingest PDF bytes uploaded from the UI."""
        self._ensure_embedding_ready()
        return self.document_manager.ingest_uploaded_bytes(
            filename=filename,
            data=data,
            chunk_size=chunk_size if chunk_size is not None else self.config.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap,
            save_to_docs=save_to_docs,
            force=force,
        )

    def ingest_directory(
        self,
        directory: Path | str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        force: bool = False,
    ) -> list[DocumentRecord]:
        """Ingest all PDFs from the local docs folder."""
        target_dir = Path(directory) if directory is not None else self.config.docs_dir
        pdf_files = (
            [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
            if target_dir.exists()
            else []
        )
        if not pdf_files:
            return []

        self._ensure_embedding_ready()
        return self.document_manager.ingest_directory(
            directory=target_dir,
            chunk_size=chunk_size if chunk_size is not None else self.config.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap,
            force=force,
        )

    def remove_document(
        self,
        document_id: str,
        delete_local_file: bool = False,
    ) -> tuple[bool, int]:
        """Delete a document and all of its vectors from ChromaDB."""
        return self.document_manager.remove_document(
            document_id=document_id,
            delete_local_file=delete_local_file,
        )

    def list_documents(self) -> list[DocumentRecord]:
        """List all tracked documents."""
        return self.document_manager.list_documents()

    def get_total_chunks(self) -> int:
        """Return total number of vector chunks stored in ChromaDB."""
        return self.vector_store.get_chunk_count()

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        chat_model: str | None = None,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        active_model = chat_model or self.config.chat_model
        effective_k = top_k if top_k is not None else self.config.top_k

        if self.vector_store.get_chunk_count() == 0:
            return RAGResponse(
                question=cleaned_question,
                answer=REFUSAL_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                is_refusal=True,
                model_used=active_model,
            )

        self._ensure_embedding_ready()
        chunks = self.retriever.retrieve(cleaned_question, top_k=effective_k)

        if not chunks:
            return RAGResponse(
                question=cleaned_question,
                answer=REFUSAL_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                is_refusal=True,
                model_used=active_model,
            )

        self._ensure_chat_ready(chat_model=active_model)
        answer = self.answer_generator.generate(
            question=cleaned_question,
            chunks=chunks,
            model_name=active_model,
        )
        citations = self.retriever.extract_citations(chunks)
        refusal = is_refusal_response(answer)

        return RAGResponse(
            question=cleaned_question,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            is_refusal=refusal,
            model_used=active_model,
        )

