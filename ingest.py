"""CLI script to ingest PDF files from the local docs/ directory into ChromaDB."""

import argparse
from pathlib import Path
import sys

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DOCS_DIR, RAGConfig
from rag_pipeline import RAGPipeline
from src.embeddings import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    format_ollama_troubleshooting,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for document ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents from docs/ into the local ChromaDB vector store."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help=f"Directory containing PDF files (default: {DOCS_DIR}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Character length per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Character overlap between consecutive chunks (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest files even if an identical SHA-256 hash is already stored.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check Ollama availability and list PDF files without embedding.",
    )
    return parser.parse_args()


def main() -> int:
    """Run local PDF ingestion from the command line."""
    args = parse_args()
    config = RAGConfig(
        docs_dir=args.docs_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    pipeline = RAGPipeline(config=config)

    pdf_files = (
        sorted(
            [p for p in args.docs_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
            key=lambda p: p.name.lower(),
        )
        if args.docs_dir.exists()
        else []
    )

    print(f"Docs directory: {args.docs_dir.resolve()}")
    print(f"PDF files found: {len(pdf_files)}")

    health = pipeline.health_check()
    print(f"Ollama URL: {health.base_url}")
    print(f"Ollama CLI on PATH: {'Yes' if health.cli_installed else 'No'}")
    print(f"Ollama service running: {'Yes' if health.service_running else 'No'}")

    if health.available_models:
        print(f"Installed Ollama models: {', '.join(health.available_models)}")
    if health.missing_models:
        print(f"Missing Ollama models: {', '.join(health.missing_models)}")

    if args.check_only:
        if not health.is_ready:
            print("\nTroubleshooting:")
            print(format_ollama_troubleshooting(health))
            return 1
        return 0

    if not pdf_files:
        print(
            f"No PDF files found in '{args.docs_dir}'. "
            "Place PDF files in docs/ or upload them through the Streamlit UI."
        )
        return 0

    try:
        records = pipeline.ingest_directory(
            directory=args.docs_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            force=args.force,
        )
    except (OllamaConnectionError, OllamaModelNotFoundError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        print("\nHow to fix:", file=sys.stderr)
        print(format_ollama_troubleshooting(health), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print("\n=== Ingestion Summary ===")
    for rec in records:
        print(
            f"- {rec.filename} | status={rec.status} | pages={rec.page_count} "
            f"| chunks={rec.chunk_count} | {rec.message}"
        )

    print(f"\nTotal chunks in ChromaDB: {pipeline.get_total_chunks()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

