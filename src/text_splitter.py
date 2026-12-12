"""Text chunking utilities preserving full source and page metadata."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.document_loader import LoadedDocument


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunking hyperparameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )


def split_loaded_document(
    loaded_doc: LoadedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split an extracted PDF document into metadata-rich LangChain Documents.

    Every produced chunk preserves:
    - source: PDF filename
    - file_path: path on disk or upload identifier
    - page: 1-indexed page number
    - document_id: deterministic document ID
    - file_hash: full SHA-256 hash
    - chunk_id: unique deterministic ID per chunk
    - chunk_index: sequential 0-based index within the document
    - page_count: total pages in the PDF
    """
    validate_chunk_params(chunk_size, chunk_overlap)

    if not loaded_doc.is_valid:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    global_chunk_index = 0

    for page in loaded_doc.pages:
        page_texts = splitter.split_text(page.text)
        for text in page_texts:
            cleaned = text.strip()
            if not cleaned:
                continue

            chunk_id = f"{loaded_doc.document_id}_p{page.page_number}_c{global_chunk_index}"
            metadata = {
                "source": loaded_doc.filename,
                "file_path": loaded_doc.file_path,
                "page": page.page_number,
                "document_id": loaded_doc.document_id,
                "file_hash": loaded_doc.file_hash,
                "chunk_id": chunk_id,
                "chunk_index": global_chunk_index,
                "page_count": loaded_doc.page_count,
            }
            chunks.append(Document(page_content=cleaned, metadata=metadata))
            global_chunk_index += 1

    return chunks

