"""Tests for PDF extraction and edge-case handling."""

from io import BytesIO
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfWriter

from src.document_loader import (
    DocumentStatus,
    load_pdf_from_bytes,
    load_pdf_from_path,
)


def _build_text_pdf_bytes(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_load_valid_multipage_pdf_from_path(tmp_path: Path) -> None:
    pdf_path = tmp_path / "valid_sample.pdf"
    pdf_path.write_bytes(
        _build_text_pdf_bytes(
            [
                "Page one discusses local RAG architecture.",
                "Page two explains ChromaDB vector storage.",
            ]
        )
    )

    loaded = load_pdf_from_path(pdf_path)

    assert loaded.is_valid is True
    assert loaded.status == DocumentStatus.SUCCESS
    assert loaded.filename == "valid_sample.pdf"
    assert loaded.page_count == 2
    assert loaded.extracted_pages == 2
    assert loaded.pages[0].page_number == 1
    assert "local RAG architecture" in loaded.pages[0].text
    assert loaded.pages[1].page_number == 2
    assert "ChromaDB" in loaded.pages[1].text
    assert len(loaded.file_hash) == 64
    assert len(loaded.document_id) == 16


def test_load_valid_pdf_from_bytes() -> None:
    raw = _build_text_pdf_bytes(["Hello from in-memory PDF bytes."])
    loaded = load_pdf_from_bytes(raw, filename="uploaded.pdf")

    assert loaded.is_valid is True
    assert loaded.status == DocumentStatus.SUCCESS
    assert loaded.page_count == 1
    assert "in-memory PDF bytes" in loaded.pages[0].text


def test_missing_file_returns_missing_status(tmp_path: Path) -> None:
    loaded = load_pdf_from_path(tmp_path / "does_not_exist.pdf")
    assert loaded.is_valid is False
    assert loaded.status == DocumentStatus.MISSING


def test_empty_zero_byte_file_returns_empty_status(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")

    loaded = load_pdf_from_path(empty_file)
    assert loaded.is_valid is False
    assert loaded.status == DocumentStatus.EMPTY


def test_zero_page_pdf_returns_empty_status() -> None:
    writer = PdfWriter()
    buf = BytesIO()
    writer.write(buf)

    loaded = load_pdf_from_bytes(buf.getvalue(), filename="zero_pages.pdf")
    assert loaded.is_valid is False
    assert loaded.status == DocumentStatus.EMPTY
    assert loaded.page_count == 0


def test_scanned_pdf_without_text_mentions_ocr() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = BytesIO()
    writer.write(buf)

    loaded = load_pdf_from_bytes(buf.getvalue(), filename="scanned.pdf")
    assert loaded.is_valid is False
    assert loaded.status == DocumentStatus.SCANNED_NO_TEXT
    assert loaded.page_count == 1
    assert "OCR" in loaded.message


def test_password_protected_pdf_handled_gracefully() -> None:
    raw = _build_text_pdf_bytes(["Confidential text."])
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("strong-password-123")

    encrypted_buf = BytesIO()
    writer.write(encrypted_buf)

    loaded = load_pdf_from_bytes(encrypted_buf.getvalue(), filename="locked.pdf")
    assert loaded.is_valid is False
    assert loaded.status == DocumentStatus.PASSWORD_PROTECTED
    assert "password" in loaded.message.lower() or "encrypted" in loaded.message.lower()


def test_corrupted_pdf_handled_gracefully() -> None:
    loaded = load_pdf_from_bytes(b"%PDF-1.4 broken binary garbage %%%", filename="bad.pdf")
    assert loaded.is_valid is False
    assert loaded.status in {DocumentStatus.CORRUPTED, DocumentStatus.ERROR}

