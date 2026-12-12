"""Persistent ChromaDB vector store wrapper using langchain-chroma."""

from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import CHROMA_COLLECTION_NAME, CHROMA_DIR


class VectorStoreError(RuntimeError):
    """Raised when a vector database operation fails."""


class VectorStoreManager:
    """Manages persistent ChromaDB storage for document chunks and embeddings."""

    def __init__(
        self,
        embedding_function: Embeddings,
        persist_directory: Path | str = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        try:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=str(self.persist_directory),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB at '{self.persist_directory}': {exc}"
            ) from exc

    @property
    def store(self) -> Chroma:
        """Expose underlying LangChain Chroma instance."""
        return self._store

    def get_chunk_count(self) -> int:
        """Return total number of stored vector chunks in the collection."""
        try:
            return int(self._store._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to query ChromaDB collection count: {exc}") from exc

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and persist document chunks into ChromaDB."""
        if not documents:
            return []

        ids = [
            str(doc.metadata.get("chunk_id") or f"chunk_{idx}")
            for idx, doc in enumerate(documents)
        ]

        try:
            return self._store.add_documents(documents=documents, ids=ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to add {len(documents)} chunk(s) to ChromaDB: {exc}"
            ) from exc

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all vector chunks belonging to a document_id.

        Returns the number of deleted chunks.
        """
        if not document_id:
            return 0

        try:
            existing: dict[str, Any] = self._store._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids_to_delete = existing.get("ids") or []
            if not ids_to_delete:
                return 0
            self._store.delete(ids=ids_to_delete)
            return len(ids_to_delete)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for document '{document_id}': {exc}"
            ) from exc

    def update_document(self, document_id: str, documents: list[Document]) -> list[str]:
        """Replace all vectors for document_id with updated chunks."""
        self.delete_by_document_id(document_id)
        return self.add_documents(documents)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        """Retrieve the top-k most similar chunks along with distance scores."""
        if not query or not query.strip():
            return []
        if k <= 0:
            raise ValueError(f"top_k must be positive, got {k}.")

        total_chunks = self.get_chunk_count()
        if total_chunks == 0:
            return []

        effective_k = min(k, total_chunks)
        try:
            return self._store.similarity_search_with_score(query=query, k=effective_k)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB similarity search failed: {exc}"
            ) from exc

    def get_document_chunk_count(self, document_id: str) -> int:
        """Count chunks currently stored in ChromaDB for a given document_id."""
        try:
            existing: dict[str, Any] = self._store._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            return len(existing.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to inspect chunks for document '{document_id}': {exc}"
            ) from exc

