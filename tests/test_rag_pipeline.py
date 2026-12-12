"""End-to-end tests for ChromaDB persistence, RAG pipeline, citations, and evaluation."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

from fpdf import FPDF
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import requests

from config import BASE_DIR, DEFAULT_EVAL_FILE, REFUSAL_MESSAGE, SYSTEM_PROMPT, RAGConfig
from rag_pipeline import RAGPipeline
from src.embeddings import check_ollama_health
from src.evaluator import evaluate_pipeline, load_evaluation_cases


class DeterministicKeywordEmbeddings(Embeddings):
    """Deterministic L2-normalized word + character-trigram hashed embedding for offline tests."""

    DIM = 256

    def _vectorize(self, text: str) -> list[float]:
        import hashlib
        import math
        import re

        vec = [0.0] * self.DIM
        cleaned = (text or "").lower()
        tokens = re.findall(r"[a-z0-9.,:-]+", cleaned)

        # Weight full words more heavily than character 3-grams.
        for tok in tokens:
            idx = int(hashlib.md5(f"w:{tok}".encode("utf-8")).hexdigest(), 16) % self.DIM
            vec[idx] += 2.0
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    tri = tok[i : i + 3]
                    t_idx = int(hashlib.md5(f"t:{tri}".encode("utf-8")).hexdigest(), 16) % self.DIM
                    vec[t_idx] += 0.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


class GroundedFakeChatModel(BaseChatModel):
    """Deterministic fake LLM that answers strictly from <context> sentences."""

    @property
    def _llm_type(self) -> str:
        return "grounded-fake-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        import re

        human_msg = str(messages[-1].content)
        context_block = ""
        question = ""
        if "<context>" in human_msg and "</context>" in human_msg:
            context_block = human_msg.split("<context>", 1)[1].split("</context>", 1)[0]
        if "Question:" in human_msg:
            question = human_msg.split("Question:", 1)[1].split("\n", 1)[0].strip()

        q_tokens = [
            tok for tok in re.findall(r"[a-z0-9]+", question.lower()) if len(tok) >= 3
        ]
        stop_words = {
            "what",
            "when",
            "where",
            "which",
            "does",
            "that",
            "this",
            "with",
            "from",
            "have",
            "their",
            "many",
            "used",
            "are",
            "the",
            "and",
            "for",
            "how",
            "why",
            "can",
            "did",
            "was",
            "who",
            "your",
            "provided",
            "documents",
            "aurora",
            "research",
            "labs",
        }
        keywords = [t for t in q_tokens if t not in stop_words]

        scored_lines: list[tuple[int, str]] = []
        for line in context_block.splitlines():
            line_clean = line.strip()
            if not line_clean or line_clean.startswith("[Excerpt") or line_clean == "---":
                continue
            line_lower = line_clean.lower()
            score = sum(1 for kw in keywords if kw in line_lower)
            if score > 0:
                scored_lines.append((score, line_clean))

        scored_lines.sort(key=lambda pair: pair[0], reverse=True)
        best_score = scored_lines[0][0] if scored_lines else 0

        if best_score < max(1, min(2, len(keywords))):
            answer = REFUSAL_MESSAGE
        else:
            answer = " ".join(line for _, line in scored_lines[:2])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


def _write_sample_pdf(path: Path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, page_text)
    pdf.output(str(path))


def _make_test_config(tmp_path: Path) -> RAGConfig:
    return RAGConfig(
        docs_dir=tmp_path / "docs",
        chroma_dir=tmp_path / "chroma_db",
        exports_dir=tmp_path / "exports",
        manifest_file=tmp_path / "chroma_db" / "document_manifest.json",
        collection_name="test_collection",
        chunk_size=500,
        chunk_overlap=100,
        top_k=3,
    )


def test_ingestion_dedup_persistence_and_removal(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    cfg.ensure_directories()

    pdf_a = cfg.docs_dir / "policy.pdf"
    _write_sample_pdf(
        pdf_a,
        [
            "Aurora Research Labs was founded in 2021 in Bengaluru.",
            "Laptop disk encryption via BitLocker is mandatory and screen auto-lock is 5 minutes.",
        ],
    )

    embeddings = DeterministicKeywordEmbeddings()
    llm = GroundedFakeChatModel()

    pipeline = RAGPipeline(config=cfg, embedding_function=embeddings, llm=llm)

    # First ingestion succeeds
    rec1 = pipeline.ingest_file(pdf_a)
    assert rec1.status == "ingested"
    assert rec1.page_count == 2
    assert rec1.chunk_count >= 2
    initial_chunks = pipeline.get_total_chunks()
    assert initial_chunks == rec1.chunk_count

    # Duplicate file (even under different filename) is skipped via SHA-256 hash
    pdf_dup = cfg.docs_dir / "policy_copy.pdf"
    pdf_dup.write_bytes(pdf_a.read_bytes())
    rec_dup = pipeline.ingest_file(pdf_dup)
    assert rec_dup.status == "duplicate_skipped"
    assert pipeline.get_total_chunks() == initial_chunks

    # Persistence across a brand new RAGPipeline instance
    restarted_pipeline = RAGPipeline(config=cfg, embedding_function=embeddings, llm=llm)
    assert restarted_pipeline.get_total_chunks() == initial_chunks
    docs = restarted_pipeline.list_documents()
    assert len(docs) == 1
    assert docs[0].filename == "policy.pdf"

    # Question answering with source citations
    response = restarted_pipeline.ask("When and where was Aurora Research Labs founded?")
    assert response.is_refusal is False
    assert "2021" in response.answer
    assert "Bengaluru" in response.answer
    assert any(c.source == "policy.pdf" and c.page == 1 for c in response.citations)

    # Unanswerable question returns standard refusal
    refusal_resp = restarted_pipeline.ask("What is the capital city of France?")
    assert refusal_resp.is_refusal is True
    assert refusal_resp.answer == REFUSAL_MESSAGE

    # Removal deletes vectors from ChromaDB and manifest
    removed, deleted_count = restarted_pipeline.remove_document(rec1.document_id)
    assert removed is True
    assert deleted_count == initial_chunks
    assert restarted_pipeline.get_total_chunks() == 0
    assert restarted_pipeline.list_documents() == []


def test_empty_vector_store_returns_refusal(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    pipeline = RAGPipeline(
        config=cfg,
        embedding_function=DeterministicKeywordEmbeddings(),
        llm=GroundedFakeChatModel(),
    )
    resp = pipeline.ask("What is the PTO policy?")
    assert resp.is_refusal is True
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.citations == []
    assert resp.retrieved_chunks == []


def test_system_prompt_contains_prompt_injection_guard() -> None:
    lowered = SYSTEM_PROMPT.lower()
    assert "untrusted" in lowered
    assert "ignore" in lowered
    assert REFUSAL_MESSAGE in SYSTEM_PROMPT


def test_ollama_health_check_handles_unreachable_and_missing_models() -> None:
    with patch("src.embeddings.requests.get", side_effect=requests.ConnectionError("refused")):
        offline = check_ollama_health(required_models=["qwen2.5:3b", "nomic-embed-text"])
        assert offline.service_running is False
        assert offline.is_ready is False
        assert "qwen2.5:3b" in offline.missing_models

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"models": [{"name": "nomic-embed-text:latest"}]}

    with patch("src.embeddings.requests.get", return_value=FakeResp()):
        partial = check_ollama_health(required_models=["qwen2.5:3b", "nomic-embed-text"])
        assert partial.service_running is True
        assert partial.is_ready is False
        assert partial.missing_models == ["qwen2.5:3b"]


def test_evaluation_dataset_and_csv_export(tmp_path: Path) -> None:
    cases = load_evaluation_cases(DEFAULT_EVAL_FILE)
    assert len(cases) >= 20
    assert any(c.answerable for c in cases)
    assert any(not c.answerable for c in cases)

    cfg = _make_test_config(tmp_path)
    cfg.docs_dir = BASE_DIR / "docs"
    pipeline = RAGPipeline(
        config=cfg,
        embedding_function=DeterministicKeywordEmbeddings(),
        llm=GroundedFakeChatModel(),
    )
    records = pipeline.ingest_directory(cfg.docs_dir)
    assert len(records) >= 2
    assert all(r.status == "ingested" for r in records)

    csv_out = tmp_path / "exports" / "eval_out.csv"
    rows, summary = evaluate_pipeline(
        pipeline=pipeline,
        cases=cases,
        output_csv_path=csv_out,
        top_k=4,
    )
    assert len(rows) == len(cases)
    assert csv_out.exists()
    assert summary.total_cases == len(cases)
    assert summary.retrieval_hit_rate > 0.7
    assert summary.unanswerable_refusal_rate >= 0.75
