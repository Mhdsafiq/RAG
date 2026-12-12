"""Transparent evaluation module for retrieval quality, refusal accuracy, and CSV export.

IMPORTANT METHODOLOGY NOTE:
Answer correctness metrics computed here (`keyword_recall`, `token_f1`, and `lexical_pass`)
are deterministic lexical heuristics comparing generated answers to reference answers and
expected keywords. They are NOT ground-truth semantic grading or LLM-based judgment.
"""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from config import DEFAULT_EVAL_FILE, EXPORTS_DIR, RAGConfig
from rag_pipeline import RAGPipeline
from src.answer_generator import is_refusal_response
from src.embeddings import OllamaConnectionError, OllamaModelNotFoundError


@dataclass
class EvaluationCase:
    """Single evaluation test item loaded from JSON."""

    id: str
    question: str
    expected_answer: str
    answerable: bool
    expected_sources: list[str]
    expected_pages: list[int]
    expected_keywords: list[str]


@dataclass
class EvaluationResultRow:
    """Per-question evaluation result exported to CSV."""

    id: str
    question: str
    answerable: bool
    expected_answer: str
    generated_answer: str
    expected_sources: str
    retrieved_sources: str
    retrieval_hit: str  # "True", "False", or "N/A" for unanswerable questions
    is_refusal: bool
    refusal_correct: bool
    keyword_recall: float
    token_f1: float
    lexical_pass: bool
    error: str = ""


@dataclass
class EvaluationSummary:
    """Aggregate evaluation report across all test cases."""

    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    retrieval_hit_rate: float
    refusal_accuracy: float
    unanswerable_refusal_rate: float
    answerable_non_refusal_rate: float
    mean_keyword_recall: float
    mean_token_f1: float
    lexical_pass_rate: float
    csv_path: Path
    methodology_note: str = (
        "Lexical heuristic only (expected keyword recall + normalized token F1); "
        "not a semantic ground-truth or LLM-judge evaluation."
    )


def _normalize_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for transparent F1 computation."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute unigram token F1 between prediction and reference text."""
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def compute_keyword_recall(prediction: str, expected_keywords: list[str]) -> float:
    """Compute fraction of expected keywords appearing case-insensitively in prediction."""
    if not expected_keywords:
        return 1.0
    lowered = (prediction or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round(hits / len(expected_keywords), 4)


def load_evaluation_cases(eval_file: Path | str = DEFAULT_EVAL_FILE) -> list[EvaluationCase]:
    """Load evaluation test cases from a JSON file."""
    path = Path(eval_file)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: '{path}'.")

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Evaluation file '{path}' must contain a non-empty JSON list.")

    cases: list[EvaluationCase] = []
    for idx, item in enumerate(raw_items, start=1):
        cases.append(
            EvaluationCase(
                id=str(item.get("id") or f"Q{idx:02d}"),
                question=str(item["question"]),
                expected_answer=str(item.get("expected_answer", "")),
                answerable=bool(item.get("answerable", True)),
                expected_sources=list(item.get("expected_sources") or []),
                expected_pages=[int(p) for p in (item.get("expected_pages") or [])],
                expected_keywords=list(item.get("expected_keywords") or []),
            )
        )
    return cases


def evaluate_pipeline(
    pipeline: RAGPipeline,
    cases: list[EvaluationCase],
    output_csv_path: Path | str | None = None,
    top_k: int | None = None,
) -> tuple[list[EvaluationResultRow], EvaluationSummary]:
    """Run all evaluation questions through the RAG pipeline and export CSV results."""
    rows: list[EvaluationResultRow] = []

    for case in cases:
        error_msg = ""
        try:
            response = pipeline.ask(case.question, top_k=top_k)
            generated_answer = response.answer
            retrieved_chunks = response.retrieved_chunks
            refused = response.is_refusal or is_refusal_response(generated_answer)
        except Exception as exc:
            generated_answer = ""
            retrieved_chunks = []
            refused = False
            error_msg = str(exc)

        retrieved_source_labels = "; ".join(
            f"{c.source}#p{c.page}" for c in retrieved_chunks
        )

        if case.answerable:
            if case.expected_sources:
                source_matched = any(
                    c.source in case.expected_sources
                    and (not case.expected_pages or c.page in case.expected_pages)
                    for c in retrieved_chunks
                )
            else:
                source_matched = len(retrieved_chunks) > 0
            retrieval_hit_str = str(source_matched)
            refusal_correct = not refused and not error_msg
            kw_recall = compute_keyword_recall(generated_answer, case.expected_keywords)
            tok_f1 = compute_token_f1(generated_answer, case.expected_answer)
            lexical_pass = refusal_correct and kw_recall >= 0.5
        else:
            retrieval_hit_str = "N/A"
            refusal_correct = refused and not error_msg
            kw_recall = 1.0 if refusal_correct else 0.0
            tok_f1 = compute_token_f1(generated_answer, case.expected_answer)
            lexical_pass = refusal_correct

        rows.append(
            EvaluationResultRow(
                id=case.id,
                question=case.question,
                answerable=case.answerable,
                expected_answer=case.expected_answer,
                generated_answer=generated_answer,
                expected_sources="; ".join(case.expected_sources),
                retrieved_sources=retrieved_source_labels,
                retrieval_hit=retrieval_hit_str,
                is_refusal=refused,
                refusal_correct=refusal_correct,
                keyword_recall=kw_recall,
                token_f1=tok_f1,
                lexical_pass=lexical_pass,
                error=error_msg,
            )
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = (
        Path(output_csv_path)
        if output_csv_path is not None
        else EXPORTS_DIR / f"evaluation_results_{timestamp}.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(EvaluationResultRow.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    answerable_rows = [r for r in rows if r.answerable]
    unanswerable_rows = [r for r in rows if not r.answerable]

    retrieval_hits = [r for r in answerable_rows if r.retrieval_hit == "True"]
    retrieval_hit_rate = (
        round(len(retrieval_hits) / len(answerable_rows), 4)
        if answerable_rows
        else 0.0
    )
    refusal_accuracy = (
        round(sum(1 for r in rows if r.refusal_correct) / len(rows), 4) if rows else 0.0
    )
    unanswerable_refusal_rate = (
        round(
            sum(1 for r in unanswerable_rows if r.refusal_correct) / len(unanswerable_rows),
            4,
        )
        if unanswerable_rows
        else 0.0
    )
    answerable_non_refusal_rate = (
        round(
            sum(1 for r in answerable_rows if r.refusal_correct) / len(answerable_rows),
            4,
        )
        if answerable_rows
        else 0.0
    )
    mean_kw_recall = (
        round(sum(r.keyword_recall for r in answerable_rows) / len(answerable_rows), 4)
        if answerable_rows
        else 0.0
    )
    mean_tok_f1 = (
        round(sum(r.token_f1 for r in rows) / len(rows), 4) if rows else 0.0
    )
    lexical_pass_rate = (
        round(sum(1 for r in rows if r.lexical_pass) / len(rows), 4) if rows else 0.0
    )

    summary = EvaluationSummary(
        total_cases=len(rows),
        answerable_cases=len(answerable_rows),
        unanswerable_cases=len(unanswerable_rows),
        retrieval_hit_rate=retrieval_hit_rate,
        refusal_accuracy=refusal_accuracy,
        unanswerable_refusal_rate=unanswerable_refusal_rate,
        answerable_non_refusal_rate=answerable_non_refusal_rate,
        mean_keyword_recall=mean_kw_recall,
        mean_token_f1=mean_tok_f1,
        lexical_pass_rate=lexical_pass_rate,
        csv_path=csv_path,
    )
    return rows, summary


def main() -> int:
    """CLI entrypoint for running RAG evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Private RAG Document Assistant against test_questions.json"
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_FILE,
        help="Path to JSON evaluation test cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override number of retrieved chunks per question.",
    )
    args = parser.parse_args()

    config = RAGConfig()
    pipeline = RAGPipeline(config=config)

    try:
        health = pipeline.health_check()
        if not health.is_ready:
            print(f"[ERROR] {health.error_message}", file=sys.stderr)
            return 1
        cases = load_evaluation_cases(args.eval_file)
    except (FileNotFoundError, ValueError, OllamaConnectionError, OllamaModelNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if pipeline.get_total_chunks() == 0:
        print(
            "[WARNING] Vector store is empty. Run `python ingest.py` first before evaluating.",
            file=sys.stderr,
        )

    _, summary = evaluate_pipeline(
        pipeline=pipeline,
        cases=cases,
        output_csv_path=args.output,
        top_k=args.top_k,
    )

    print("\n=== Evaluation Summary ===")
    print(f"Total cases:                  {summary.total_cases}")
    print(f"Answerable / Unanswerable:    {summary.answerable_cases} / {summary.unanswerable_cases}")
    print(f"Retrieval hit rate:           {summary.retrieval_hit_rate:.1%}")
    print(f"Refusal accuracy (overall):   {summary.refusal_accuracy:.1%}")
    print(f"Unanswerable refusal rate:    {summary.unanswerable_refusal_rate:.1%}")
    print(f"Mean keyword recall (ans.):   {summary.mean_keyword_recall:.1%}")
    print(f"Mean token F1:                {summary.mean_token_f1:.4f}")
    print(f"Lexical pass rate:            {summary.lexical_pass_rate:.1%}")
    print(f"Exported CSV:                 {summary.csv_path}")
    print(f"Note: {summary.methodology_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

