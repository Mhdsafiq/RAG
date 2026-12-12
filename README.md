# Private RAG Document Assistant

A 100% local, privacy-preserving Retrieval-Augmented Generation (RAG) Document Q&A Assistant built with Python, LangChain, Ollama, ChromaDB, PyPDF, and Streamlit. All document parsing, embedding generation, vector storage, and LLM inference run locally on your Windows laptop with **no paid APIs, no API keys, and no cloud dependencies**.

---

## 1. Project Overview

**Private RAG Document Assistant** lets you upload PDF documents (or sync a local `docs/` folder) and ask natural-language questions about their contents. Every answer is grounded strictly in retrieved document excerpts and includes exact source filenames and page numbers, plus expandable excerpts so you can verify every claim. If the documents do not contain the answer, the assistant explicitly responds:

> `I don't know based on the provided documents.`

---

## 2. What RAG Means and Why It Is Useful

**Retrieval-Augmented Generation (RAG)** is an AI architecture that pairs a semantic search retriever with a generative language model:

1. **Retrieval:** When you ask a question, the system searches your indexed documents for the most relevant text passages.
2. **Augmentation:** Those retrieved passages are inserted into the model's prompt as grounded context.
3. **Generation:** The language model answers your question using only the retrieved passages.

**Why RAG is useful:**
- **Privacy & Sovereignty:** Your PDFs never leave your laptop.
- **Up-to-Date & Domain-Specific Knowledge:** Ask questions about private handbooks, reports, or contracts without fine-tuning a model.
- **Reduced Hallucination & Verifiable Citations:** Every response points back to exact PDF filenames and page numbers.
- **Zero Ongoing API Cost:** Runs on local open-weights models via Ollama.

---

## 3. System Architecture & Data Flow

```text
+-------------------+       +------------------------+       +---------------------------+
|  PDF Files        | ----> |  PyPDF Loader          | ----> | RecursiveCharacter        |
|  (UI or docs/)    |       |  (SHA-256 + edge-case  |       | TextSplitter (1000 / 200) |
+-------------------+       |   handling)            |       +-------------+-------------+
                            +------------------------+                     |
                                                                           v
+-------------------+       +------------------------+       +---------------------------+
|  ChromaDB         | <---- |  OllamaEmbeddings      | <---- | Metadata-Enriched Chunks  |
|  (chroma_db/)     |       |  (nomic-embed-text)    |       | (source, page, doc_id)    |
+---------+---------+       +------------------------+       +---------------------------+
          |
          | Similarity Search (top_k = 4)
          v
+-------------------+       +------------------------+       +---------------------------+
|  User Question    | ----> |  DocumentRetriever     | ----> |  ChatOllama (qwen2.5:3b)  |
|  (Streamlit UI)   |       |  (Top-k Chunks + Meta) |       |  Strict Grounded Prompt   |
+-------------------+       +------------------------+       +-------------+-------------+
                                                                           |
                                                                           v
                                                             +---------------------------+
                                                             | Answer + Source Citations |
                                                             | & Expandable Excerpts     |
                                                             +---------------------------+
```

### Core RAG Concepts Explained

- **Chunking (`RecursiveCharacterTextSplitter`):** Splits long PDF pages into smaller overlapping segments (default `1000` characters with `200` characters overlap) so embeddings stay focused and sentences split at boundaries remain searchable.
- **Embeddings (`nomic-embed-text`):** Converts each text chunk and user question into dense numerical vectors that capture semantic meaning, enabling similarity matching beyond exact keyword overlap.
- **Vector Database (`ChromaDB`):** Stores text chunks, embeddings, and metadata (`source`, `page`, `document_id`, `chunk_id`) persistently on disk in `chroma_db/` so indexed documents survive restarts.
- **Retrieval (`DocumentRetriever`):** Embeds the user query and retrieves the `top_k` (default `4`) closest chunks from ChromaDB.
- **Generation (`ChatOllama` with `qwen2.5:3b`):** Generates concise answers strictly from `<context>` excerpts while treating retrieved text as untrusted data (defending against prompt injection inside PDFs).

---

## 4. Technology Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.11+ (tested on Python 3.12.13) |
| Orchestration | LangChain (`langchain`, `langchain-core`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`) |
| Local LLM Inference | Ollama (`qwen2.5:3b` default) |
| Local Embeddings | Ollama (`nomic-embed-text`) |
| Vector Database | ChromaDB (persistent local storage in `chroma_db/`) |
| PDF Extraction | PyPDF |
| Frontend UI | Streamlit |
| Testing | pytest |

---

## 5. Project Structure

```text
private-rag-document-assistant/
  app.py                    # Streamlit chat UI & document library
  ingest.py                 # CLI script to ingest PDFs from docs/
  rag_pipeline.py           # End-to-end RAGPipeline orchestrator
  config.py                 # Centralized configuration and prompts
  requirements.txt          # Python dependencies
  README.md                 # Documentation
  .gitignore
  docs/                     # Local PDF folder (includes 2 sample PDFs)
  chroma_db/                # Persistent ChromaDB vector store & manifest
  src/
    __init__.py
    document_loader.py      # PyPDF extraction + corrupted/scanned/encrypted handling
    text_splitter.py        # RecursiveCharacterTextSplitter + metadata preservation
    embeddings.py           # OllamaEmbeddings + Ollama health & model checks
    vector_store.py         # ChromaDB persistent storage wrapper
    retriever.py            # Top-k retrieval & citation deduplication
    answer_generator.py     # ChatOllama grounded answer generation
    document_manager.py     # SHA-256 deduplication, manifest, deletion
    evaluator.py            # Retrieval, refusal, and transparent lexical evaluation
  tests/
    test_document_loader.py
    test_text_splitter.py
    test_rag_pipeline.py
  evaluation/
    test_questions.json     # 22 sample test cases (14 answerable, 8 unanswerable)
  exports/                  # Evaluation CSV export directory
```

---

## 6. Windows Installation & Setup

### Step 1: Install Python 3.11+
Download and install Python 3.11 or 3.12 from [python.org](https://www.python.org/downloads/windows/) (check **"Add Python to PATH"** during setup).

### Step 2: Install Ollama for Windows
1. Download the Windows installer from [ollama.com/download](https://ollama.com/download) and install it.
2. Verify Ollama is running (the desktop tray app starts automatically, or run `ollama serve` in a terminal).
3. Pull the required local models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Verify both models appear:

```powershell
ollama list
```

### Step 3: Create Virtual Environment & Install Dependencies

From the `private-rag-document-assistant/` root directory:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 7. Usage Instructions

### Option A: Ingest Local PDFs via CLI

Place PDF files in the `docs/` folder (two sample PDFs are already included: `sample_rag_architecture.pdf` and `sample_acme_handbook.pdf`), then run:

```powershell
python ingest.py
```

Useful flags:
- `python ingest.py --check-only` — Verify Ollama connection, installed models, and PDFs found without embedding.
- `python ingest.py --chunk-size 800 --chunk-overlap 150` — Override chunking parameters.
- `python ingest.py --force` — Re-embed and update files even if their SHA-256 hash already exists.

### Option B: Launch the Streamlit Web App

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser:
1. Check the **System & Settings** sidebar to confirm Ollama and required models are ready.
2. Upload one or more PDFs via **Upload Documents** (or click **Sync Local docs/ Folder**).
3. Ask questions in the chat input box at the bottom.
4. Inspect **Sources** and expand **View Retrieved Excerpts** under any response.
5. Remove documents anytime from the **Document Library** sidebar.

---

## 8. Running Automated Tests

Run the unit and integration test suite using:

```powershell
pytest tests/ -v
```

The test suite verifies PDF edge-case handling (missing, empty, 0-page, scanned/OCR-needed, password-protected, corrupted), chunk metadata preservation, ChromaDB persistence, SHA-256 deduplication, document removal, prompt-injection system guards, Ollama error handling, and evaluation CSV export.

---

## 9. Running the Evaluation Module

Once Ollama is running and `docs/` has been ingested (`python ingest.py`), run:

```powershell
python -m src.evaluator
```

Optional arguments:
- `--eval-file evaluation/test_questions.json`
- `--output exports/my_eval.csv`
- `--top-k 4`

**Metrics Reported:**
- **Retrieval Hit Rate:** Fraction of answerable questions where at least one retrieved chunk matches the expected source filename and page number.
- **Refusal Accuracy & Unanswerable Refusal Rate:** Whether the assistant refuses unanswerable questions and answers answerable ones.
- **Keyword Recall & Token F1 (`lexical_pass`):** Deterministic lexical overlap metrics comparing generated answers against expected keywords and reference answers. *Note: These are transparent lexical heuristics, not semantic ground-truth or LLM-judge grades.*

Results are automatically exported to `exports/evaluation_results_<timestamp>.csv`.

---

## 10. Example Questions & Expected Behavior

Using the included sample PDFs (`sample_rag_architecture.pdf` and `sample_acme_handbook.pdf`):

| Question | Expected Behavior |
| :--- | :--- |
| *"What is the default chat model used by the Private RAG Document Assistant?"* | Answers `qwen2.5:3b` via Ollama, citing `sample_rag_architecture.pdf (p. 1)`. |
| *"What are the default chunk size and chunk overlap settings?"* | Answers `1000` characters and `200` characters, citing `sample_rag_architecture.pdf (p. 2)`. |
| *"What is the one-time home-office ergonomics stipend?"* | Answers `INR 35,000` within the first `90` days, citing `sample_acme_handbook.pdf (p. 3)`. |
| *"Does Aurora Research Labs offer pet insurance?"* | Refuses cleanly: `I don't know based on the provided documents.` |

---

## 11. Common Errors & Troubleshooting

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `Cannot connect to Ollama at http://127.0.0.1:11434` | Ollama is not installed or service is stopped. | Install Ollama and run `ollama serve` (or start the Ollama desktop app). |
| `Missing required Ollama model(s): qwen2.5:3b` | Model has not been pulled locally. | Run `ollama pull qwen2.5:3b` and `ollama pull nomic-embed-text`. |
| `Scanned or image-only PDFs require OCR` | PDF contains scanned images with no text layer. | Run an offline OCR tool (e.g., Tesseract / OCRmyPDF) on the PDF before uploading. |
| `File is password-protected` | PDF is encrypted with a user password. | Decrypt/unlock the PDF before uploading. |
| Slow first query | Ollama is loading `qwen2.5:3b` into RAM/VRAM. | Subsequent queries in the same session will be significantly faster. |

---

## 12. Limitations & Future Improvements

**Current Limitations:**
- **No Built-in OCR:** Image-only/scanned PDFs cannot be extracted by PyPDF directly and require external OCR preprocessing.
- **Single-Turn Retrieval:** Each question embeds the standalone user message rather than rewriting multi-turn coreferences (e.g., "tell me more about that").
- **Lexical Evaluation Heuristic:** Automated evaluation checks keyword/token overlap and refusal accuracy rather than human or semantic grading.
- **PDF-Only Ingestion:** Currently supports `.pdf` files only.

**Future Improvements:**
- Optional offline Tesseract OCR fallback for scanned PDFs.
- Hybrid search combining BM25 keyword matching with dense vector similarity + cross-encoder reranking.
- Support for `.docx`, `.md`, and `.txt` files.
- Conversational query-condensation for multi-turn follow-up questions.

