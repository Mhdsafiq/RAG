"""Document ingestion, deduplication, manifest tracking, and deletion."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DOCS_DIR, MANIFEST_FILE
from src.document_loader import (
    DocumentStatus,
    LoadedDocument,
    compute_bytes_hash,
    compute_file_hash,
    load_pdf_from_bytes,
    load_pdf_from_path,
)
from src.text_splitter import split_loaded_document, validate_chunk_params
from src.vector_store import VectorStoreManager


@dataclass
class DocumentRecord:
    """Persistent metadata record for an uploaded or ingested PDF document."""

    document_id: str
    filename: str
    file_path: str
    file_hash: str
    page_count: int
    extracted_pages: int
    chunk_count: int
    status: str  # ingested | duplicate_skipped | scanned_no_text | password_protected | corrupted | empty | error
    message: str
    ingested_at: str


class DocumentManager:
    """Coordinates PDF loading, chunking, deduplication, and ChromaDB persistence."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        docs_dir: Path | str = DOCS_DIR,
        manifest_file: Path | str = MANIFEST_FILE,
    ) -> None:
        self.vector_store = vector_store
        self.docs_dir = Path(docs_dir)
        self.manifest_file = Path(manifest_file)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DocumentRecord] = self._load_manifest()

    def _load_manifest(self) -> dict[str, DocumentRecord]:
        """Load document manifest from disk, returning empty map if missing."""
        if not self.manifest_file.exists():
            return {}
        try:
            raw = json.loads(self.manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Failed to read document manifest at '{self.manifest_file}': {exc}"
            ) from exc

        records: dict[str, DocumentRecord] = {}
        for doc_id, item in raw.items():
            records[doc_id] = DocumentRecord(**item)
        return records

    def _save_manifest(self) -> None:
        """Persist document manifest to disk."""
        payload = {doc_id: asdict(rec) for doc_id, rec in self._records.items()}
        self.manifest_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_documents(self) -> list[DocumentRecord]:
        """Return all tracked document records sorted by ingestion timestamp descending."""
        return sorted(
            self._records.values(),
            key=lambda r: (r.ingested_at, r.filename.lower()),
            reverse=True,
        )

    def get_ingested_count(self) -> int:
        """Count successfully ingested documents."""
        return sum(1 for rec in self._records.values() if rec.status == "ingested")

    def _find_ingested_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Find an already-ingested document matching the given SHA-256 hash."""
        for rec in self._records.values():
            if rec.status == "ingested" and rec.file_hash == file_hash:
                return rec
        return None

    def _find_records_by_filename(self, filename: str) -> list[DocumentRecord]:
        """Return any existing records with the same filename."""
        return [rec for rec in self._records.values() if rec.filename == filename]

    def _process_loaded_document(
        self,
        loaded: LoadedDocument,
        chunk_size: int,
        chunk_overlap: int,
        force: bool = False,
    ) -> DocumentRecord:
        """Split, embed, and store a LoadedDocument, updating the manifest."""
        now_iso = datetime.now(timezone.utc).isoformat()

        if not loaded.is_valid:
            record_key = loaded.document_id or f"failed_{loaded.filename}"
            record = DocumentRecord(
                document_id=record_key,
                filename=loaded.filename,
                file_path=loaded.file_path,
                file_hash=loaded.file_hash,
                page_count=loaded.page_count,
                extracted_pages=loaded.extracted_pages,
                chunk_count=0,
                status=loaded.status.value,
                message=loaded.message,
                ingested_at=now_iso,
            )
            self._records[record_key] = record
            self._save_manifest()
            return record

        # Remove any stale failed record or older version of the same filename.
        for existing in self._find_records_by_filename(loaded.filename):
            if existing.document_id != loaded.document_id or force:
                if existing.status == "ingested":
                    self.vector_store.delete_by_document_id(existing.document_id)
                self._records.pop(existing.document_id, None)

        chunks = split_loaded_document(
            loaded,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            record = DocumentRecord(
                document_id=loaded.document_id,
                filename=loaded.filename,
                file_path=loaded.file_path,
                file_hash=loaded.file_hash,
                page_count=loaded.page_count,
                extracted_pages=loaded.extracted_pages,
                chunk_count=0,
                status=DocumentStatus.EMPTY.value,
                message=f"No text chunks produced for '{loaded.filename}'.",
                ingested_at=now_iso,
            )
            self._records[loaded.document_id] = record
            self._save_manifest()
            return record

        # Replace vectors cleanly if force=True or updating an existing document_id.
        self.vector_store.update_document(loaded.document_id, chunks)

        record = DocumentRecord(
            document_id=loaded.document_id,
            filename=loaded.filename,
            file_path=loaded.file_path,
            file_hash=loaded.file_hash,
            page_count=loaded.page_count,
            extracted_pages=loaded.extracted_pages,
            chunk_count=len(chunks),
            status="ingested",
            message=f"Ingested {len(chunks)} chunk(s) from {loaded.page_count} page(s).",
            ingested_at=now_iso,
        )
        self._records[loaded.document_id] = record
        self._save_manifest()
        return record

    def ingest_file(
        self,
        file_path: Path | str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        force: bool = False,
    ) -> DocumentRecord:
        """Ingest a PDF file from disk with duplicate hash detection."""
        validate_chunk_params(chunk_size, chunk_overlap)
        path = Path(file_path)

        if path.exists() and path.is_file() and path.stat().st_size > 0 and not force:
            file_hash = compute_file_hash(path)
            existing = self._find_ingested_by_hash(file_hash)
            if existing is not None:
                return DocumentRecord(
                    document_id=existing.document_id,
                    filename=path.name,
                    file_path=str(path.resolve()),
                    file_hash=file_hash,
                    page_count=existing.page_count,
                    extracted_pages=existing.extracted_pages,
                    chunk_count=existing.chunk_count,
                    status="duplicate_skipped",
                    message=(
                        f"Skipped '{path.name}': identical content already ingested "
                        f"as '{existing.filename}'."
                    ),
                    ingested_at=existing.ingested_at,
                )

        loaded = load_pdf_from_path(path)
        return self._process_loaded_document(
            loaded=loaded,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force=force,
        )

    def ingest_uploaded_bytes(
        self,
        filename: str,
        data: bytes,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        save_to_docs: bool = True,
        force: bool = False,
    ) -> DocumentRecord:
        """Ingest a PDF uploaded via the Streamlit interface."""
        validate_chunk_params(chunk_size, chunk_overlap)
        safe_name = Path(filename).name

        if data and not force:
            file_hash = compute_bytes_hash(data)
            existing = self._find_ingested_by_hash(file_hash)
            if existing is not None:
                return DocumentRecord(
                    document_id=existing.document_id,
                    filename=safe_name,
                    file_path=existing.file_path,
                    file_hash=file_hash,
                    page_count=existing.page_count,
                    extracted_pages=existing.extracted_pages,
                    chunk_count=existing.chunk_count,
                    status="duplicate_skipped",
                    message=(
                        f"Skipped '{safe_name}': identical content already ingested "
                        f"as '{existing.filename}'."
                    ),
                    ingested_at=existing.ingested_at,
                )

        target_path = self.docs_dir / safe_name
        if save_to_docs and data:
            target_path.write_bytes(data)

        loaded = load_pdf_from_bytes(
            data=data,
            filename=safe_name,
            file_path=str(target_path.resolve()) if save_to_docs else safe_name,
        )
        return self._process_loaded_document(
            loaded=loaded,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force=force,
        )

    def ingest_directory(
        self,
        directory: Path | str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        force: bool = False,
    ) -> list[DocumentRecord]:
        """Ingest all PDF files in the configured docs directory."""
        validate_chunk_params(chunk_size, chunk_overlap)
        target_dir = Path(directory) if directory is not None else self.docs_dir
        if not target_dir.exists():
            return []

        pdf_files = sorted(
            [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
            key=lambda p: p.name.lower(),
        )
        results: list[DocumentRecord] = []
        for pdf_path in pdf_files:
            results.append(
                self.ingest_file(
                    file_path=pdf_path,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    force=force,
                )
            )
        return results

    def remove_document(
        self,
        document_id: str,
        delete_local_file: bool = False,
    ) -> tuple[bool, int]:
        """Remove a document from ChromaDB and the manifest.

        Returns (removed_from_manifest, deleted_vector_count).
        """
        record = self._records.get(document_id)
        deleted_vectors = self.vector_store.delete_by_document_id(document_id)

        if record is None:
            return False, deleted_vectors

        if delete_local_file and record.file_path:
            local_path = Path(record.file_path)
            if local_path.exists() and local_path.is_file():
                try:
                    if local_path.resolve().parent == self.docs_dir.resolve():
                        local_path.unlink()
                except OSError:
                    pass

        self._records.pop(document_id, None)
        self._save_manifest()
        return True, deleted_vectors

