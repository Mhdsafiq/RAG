"""Document retrieval and citation formatting utilities."""

from dataclasses import dataclass

from config import DEFAULT_TOP_K
from src.vector_store import VectorStoreManager


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with provenance metadata and similarity score."""

    content: str
    source: str
    page: int
    document_id: str
    chunk_id: str
    score: float


@dataclass
class SourceCitation:
    """Deduplicated source citation (PDF filename + page number)."""

    source: str
    page: int

    def format_label(self) -> str:
        """Return a human-readable citation label."""
        return f"{self.source} (Page {self.page})"


class DocumentRetriever:
    """Retrieves relevant chunks from the vector database for a user query."""

    def __init__(self, vector_store: VectorStoreManager, top_k: int = DEFAULT_TOP_K) -> None:
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return top-k relevant chunks ordered by vector similarity."""
        k = top_k if top_k is not None else self.top_k
        results = self.vector_store.similarity_search_with_score(query=query, k=k)

        chunks: list[RetrievedChunk] = []
        for doc, score in results:
            meta = doc.metadata or {}
            chunks.append(
                RetrievedChunk(
                    content=doc.page_content,
                    source=str(meta.get("source", "Unknown")),
                    page=int(meta.get("page", 0)),
                    document_id=str(meta.get("document_id", "")),
                    chunk_id=str(meta.get("chunk_id", "")),
                    score=float(score),
                )
            )
        return chunks

    @staticmethod
    def build_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a labeled context block for the prompt."""
        if not chunks:
            return ""

        formatted_parts: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            header = f"[Excerpt {idx} | Source: {chunk.source} | Page: {chunk.page}]"
            formatted_parts.append(f"{header}\n{chunk.content}")
        return "\n\n---\n\n".join(formatted_parts)

    @staticmethod
    def extract_citations(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
        """Return deduplicated (source, page) citations preserving retrieval order."""
        seen: set[tuple[str, int]] = set()
        citations: list[SourceCitation] = []
        for chunk in chunks:
            key = (chunk.source, chunk.page)
            if key not in seen:
                seen.add(key)
                citations.append(SourceCitation(source=chunk.source, page=chunk.page))
        return citations

