"""PDF document extraction with graceful handling of edge cases."""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError


class DocumentStatus(str, Enum):
    """Possible outcomes when loading and extracting text from a PDF."""

    SUCCESS = "success"
    EMPTY = "empty"
    SCANNED_NO_TEXT = "scanned_no_text"
    PASSWORD_PROTECTED = "password_protected"
    CORRUPTED = "corrupted"
    MISSING = "missing"
    ERROR = "error"


@dataclass
class PageText:
    """Extracted text for a single PDF page."""

    page_number: int  # 1-indexed page number
    text: str


@dataclass
class LoadedDocument:
    """Result of loading and extracting text from a PDF file."""

    filename: str
    file_path: str
    file_hash: str
    document_id: str
    page_count: int = 0
    extracted_pages: int = 0
    pages: list[PageText] = field(default_factory=list)
    status: DocumentStatus = DocumentStatus.SUCCESS
    message: str = ""

    @property
    def is_valid(self) -> bool:
        """Return True if usable text was extracted from the PDF."""
        return self.status == DocumentStatus.SUCCESS and len(self.pages) > 0


def compute_bytes_hash(data: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file on disk using streaming reads."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _extract_from_stream(
    stream: BinaryIO,
    filename: str,
    file_path: str,
    file_hash: str,
) -> LoadedDocument:
    """Extract per-page text from an opened binary PDF stream."""
    document_id = file_hash[:16]

    try:
        reader = PdfReader(stream, strict=False)
    except (PdfReadError, EOFError, ValueError, OSError) as exc:
        return LoadedDocument(
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            document_id=document_id,
            status=DocumentStatus.CORRUPTED,
            message=f"Could not read PDF '{filename}'. The file may be corrupted or invalid ({exc}).",
        )
    except Exception as exc:
        return LoadedDocument(
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            document_id=document_id,
            status=DocumentStatus.ERROR,
            message=f"Unexpected error opening '{filename}': {exc}",
        )

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                return LoadedDocument(
                    filename=filename,
                    file_path=file_path,
                    file_hash=file_hash,
                    document_id=document_id,
                    status=DocumentStatus.PASSWORD_PROTECTED,
                    message=(
                        f"'{filename}' is password-protected. "
                        "Please unlock or remove the password before uploading."
                    ),
                )
        except Exception as exc:
            return LoadedDocument(
                filename=filename,
                file_path=file_path,
                file_hash=file_hash,
                document_id=document_id,
                status=DocumentStatus.PASSWORD_PROTECTED,
                message=(
                    f"'{filename}' is encrypted and could not be decrypted ({exc}). "
                    "Please provide an unlocked PDF."
                ),
            )

    try:
        total_pages = len(reader.pages)
    except (PdfReadError, FileNotDecryptedError, Exception) as exc:
        return LoadedDocument(
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            document_id=document_id,
            status=DocumentStatus.CORRUPTED,
            message=f"Failed to read pages from '{filename}': {exc}",
        )

    if total_pages == 0:
        return LoadedDocument(
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            document_id=document_id,
            page_count=0,
            status=DocumentStatus.EMPTY,
            message=f"'{filename}' contains 0 pages and has no content to index.",
        )

    extracted: list[PageText] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except FileNotDecryptedError:
            return LoadedDocument(
                filename=filename,
                file_path=file_path,
                file_hash=file_hash,
                document_id=document_id,
                page_count=total_pages,
                status=DocumentStatus.PASSWORD_PROTECTED,
                message=f"'{filename}' is password-protected and cannot be read.",
            )
        except Exception:
            # Skip individual unreadable page objects while attempting remaining pages.
            raw_text = ""

        cleaned_text = raw_text.strip()
        if cleaned_text:
            extracted.append(PageText(page_number=index, text=cleaned_text))

    if not extracted:
        return LoadedDocument(
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            document_id=document_id,
            page_count=total_pages,
            extracted_pages=0,
            status=DocumentStatus.SCANNED_NO_TEXT,
            message=(
                f"No extractable text found in '{filename}' ({total_pages} page(s)). "
                "Scanned or image-only PDFs require OCR before they can be indexed."
            ),
        )

    return LoadedDocument(
        filename=filename,
        file_path=file_path,
        file_hash=file_hash,
        document_id=document_id,
        page_count=total_pages,
        extracted_pages=len(extracted),
        pages=extracted,
        status=DocumentStatus.SUCCESS,
        message=f"Extracted text from {len(extracted)} of {total_pages} page(s).",
    )


def load_pdf_from_path(file_path: Path | str) -> LoadedDocument:
    """Load and extract text from a PDF file path."""
    path = Path(file_path)
    filename = path.name

    if not path.exists() or not path.is_file():
        return LoadedDocument(
            filename=filename,
            file_path=str(path),
            file_hash="",
            document_id="",
            status=DocumentStatus.MISSING,
            message=f"File not found: '{path}'.",
        )

    if path.stat().st_size == 0:
        return LoadedDocument(
            filename=filename,
            file_path=str(path),
            file_hash=compute_bytes_hash(b""),
            document_id="",
            status=DocumentStatus.EMPTY,
            message=f"'{filename}' is an empty 0-byte file.",
        )

    file_hash = compute_file_hash(path)
    with path.open("rb") as fh:
        return _extract_from_stream(
            stream=fh,
            filename=filename,
            file_path=str(path.resolve()),
            file_hash=file_hash,
        )


def load_pdf_from_bytes(
    data: bytes,
    filename: str,
    file_path: str = "",
) -> LoadedDocument:
    """Load and extract text from in-memory PDF bytes (e.g., Streamlit uploads)."""
    if not data:
        return LoadedDocument(
            filename=filename,
            file_path=file_path or filename,
            file_hash=compute_bytes_hash(b""),
            document_id="",
            status=DocumentStatus.EMPTY,
            message=f"Uploaded file '{filename}' is empty (0 bytes).",
        )

    file_hash = compute_bytes_hash(data)
    stream = BytesIO(data)
    return _extract_from_stream(
        stream=stream,
        filename=filename,
        file_path=file_path or filename,
        file_hash=file_hash,
    )

