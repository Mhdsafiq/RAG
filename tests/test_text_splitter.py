"""Tests for text chunking and metadata preservation."""

import pytest

from src.document_loader import DocumentStatus, LoadedDocument, PageText
from src.text_splitter import split_loaded_document, validate_chunk_params


def test_split_preserves_metadata_across_pages() -> None:
    long_page_1 = ("Alpha sentence about vector search. " * 40).strip()
    long_page_2 = ("Beta sentence about Ollama inference. " * 40).strip()

    loaded = LoadedDocument(
        filename="architecture.pdf",
        file_path="/docs/architecture.pdf",
        file_hash="a" * 64,
        document_id="a" * 16,
        page_count=2,
        extracted_pages=2,
        pages=[
            PageText(page_number=1, text=long_page_1),
            PageText(page_number=2, text=long_page_2),
        ],
        status=DocumentStatus.SUCCESS,
    )

    chunks = split_loaded_document(loaded, chunk_size=300, chunk_overlap=50)

    assert len(chunks) >= 4
    seen_ids: set[str] = set()
    pages_seen: set[int] = set()

    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 300
        assert chunk.metadata["source"] == "architecture.pdf"
        assert chunk.metadata["file_path"] == "/docs/architecture.pdf"
        assert chunk.metadata["document_id"] == "a" * 16
        assert chunk.metadata["file_hash"] == "a" * 64
        assert chunk.metadata["page_count"] == 2
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["page"] in {1, 2}
        pages_seen.add(chunk.metadata["page"])
        seen_ids.add(chunk.metadata["chunk_id"])

    assert pages_seen == {1, 2}
    assert len(seen_ids) == len(chunks)


def test_invalid_loaded_document_returns_empty_list() -> None:
    invalid_doc = LoadedDocument(
        filename="empty.pdf",
        file_path="empty.pdf",
        file_hash="b" * 64,
        document_id="b" * 16,
        status=DocumentStatus.EMPTY,
    )
    assert split_loaded_document(invalid_doc) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-100, 10),
        (500, -1),
        (500, 500),
        (500, 600),
    ],
)
def test_validate_chunk_params_rejects_invalid_values(
    chunk_size: int, chunk_overlap: int
) -> None:
    with pytest.raises(ValueError):
        validate_chunk_params(chunk_size, chunk_overlap)

