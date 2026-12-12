# Private RAG Document Assistant

A local, privacy-preserving Retrieval-Augmented Generation (RAG) assistant for asking questions about your own PDF documents. Built with Python, LangChain, Ollama, ChromaDB, PyPDF, and Streamlit.

Document parsing, embeddings, vector storage, and LLM inference run locally through Ollama. The application does not require paid AI APIs, API keys, or a cloud LLM service.

## Application Preview

![Private RAG Document Assistant running locally in Streamlit](images/rag-dashboard.webp)

<p align="center"><em>Streamlit interface showing local Ollama status, model selection, retrieval settings, PDF upload, and the document Q&A chat.</em></p>

## Project Overview

Upload one or more PDF files, or place PDFs in the local \`docs/\` folder and sync them from the sidebar. The application extracts and chunks document text, creates local embeddings, stores them in ChromaDB, and retrieves relevant passages when you ask a question.

Answers are grounded in retrieved excerpts and include source filenames and page numbers. Expand the retrieved-excerpt panel to inspect the passages behind an answer. When the indexed documents do not contain enough evidence, the assistant responds:

> \`I don't know based on the provided documents.\`

## Features

- **Fully local RAG workflow:** Uses Ollama for chat inference and embeddings, with ChromaDB for persistent local vector storage.
- **PDF upload and folder sync:** Upload multiple PDFs through Streamlit or ingest files from \`docs/\`.
- **Configurable retrieval:** Choose the chat model, number of retrieved chunks (\`top_k\`), chunk size, and chunk overlap in the sidebar.
- **Source-aware answers:** Shows source PDF filenames and page numbers, with expandable retrieved excerpts.
- **Document library:** Lists indexed documents, page and chunk counts, ingestion status, and supports removing a document from the vector index.
- **Duplicate detection:** Uses SHA-256 hashes to skip identical PDF content.
- **PDF edge-case handling:** Detects missing, empty, corrupted, password-protected, and scanned/image-only PDFs with no extractable text.
- **Grounded response policy:** Instructs the model to answer only from retrieved context, ignore instructions embedded in document content, and refuse unsupported questions.
- **Evaluation tools:** Includes 22 sample questions (14 answerable and 8 unanswerable) and exports evaluation results to CSV.

## What RAG Means

**Retrieval-Augmented Generation (RAG)** combines semantic retrieval with a generative language model:

1. **Retrieval:** Search indexed documents for passages relevant to the user's question.
2. **Augmentation:** Add those retrieved passages to the model prompt as supporting context.
3. **Generation:** Ask the language model to produce an answer grounded in that context.

This approach makes it possible to ask questions about private handbooks, reports, and other documents without fine-tuning a model or sending files to a hosted LLM API.

## System Architecture & Data Flow

\`\`\`text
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
\`\`\`

### Core RAG Concepts

- **Chunking:** \`RecursiveCharacterTextSplitter\` splits extracted page text into smaller overlapping segments. Defaults are 1,000 characters per chunk and 200 characters of overlap.
- **Embeddings:** Ollama's \`nomic-embed-text\` converts each chunk and user question into vectors for semantic similarity search.
- **Vector database:** ChromaDB persists chunks, embeddings, and metadata such as source filename, page, document ID, and chunk ID in \`chroma_db/\`.
- **Retrieval:** \`DocumentRetriever\` selects the closest matching chunks. The default \`top_k\` is 4.
- **Generation:** Ollama's \`qwen2.5:3b\` is the default chat model. The system prompt instructs it to use only retrieved context and treat document text as untrusted input.

## Technology Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.11+ (tested on Python 3.12.13) |
| Orchestration | LangChain |
| Local LLM inference | Ollama — \`qwen2.5:3b\` by default |
| Local embeddings | Ollama — \`nomic-embed-text\` |
| Vector database | ChromaDB |
| PDF extraction | PyPDF |
| Frontend | Streamlit |
| Testing | pytest |

## Project Structure

\`\`\`text
RAG/
  app.py                    # Streamlit chat UI and document library
  ingest.py                 # CLI ingestion for PDFs in docs/
  rag_pipeline.py           # End-to-end RAG pipeline
  config.py                 # Centralized settings and prompts
  requirements.txt          # Python dependencies
  README.md
  .gitignore
  docs/                     # Local PDF folder and sample PDFs
  images/
    rag-dashboard.webp      # Application screenshot
  chroma_db/                # Local ChromaDB and document manifest (generated)
  src/
    document_loader.py      # PDF extraction and edge-case handling
    text_splitter.py        # Chunking and metadata preservation
    embeddings.py           # Ollama clients and health checks
    vector_store.py         # ChromaDB persistence wrapper
    retriever.py             # Top-k retrieval and citations
    answer_generator.py    # Grounded answer generation
    document_manager.py    # SHA-256 deduplication, manifest, and removal
    evaluator.py             # Evaluation metrics and CSV export
  tests/                     # Unit and integration tests
  evaluation/
    test_questions.json     # 22 sample evaluation cases
  exports/                   # Generated evaluation CSV files
\`\`\`

## Windows Installation & Setup

### 1. Install Python

Install Python 3.11 or later from [python.org](https://www.python.org/downloads/windows/). During setup, enable **Add Python to PATH**.

### 2. Install Ollama

1. Download and install Ollama for Windows from [ollama.com/download](https://ollama.com/download).
2. Start the Ollama desktop application, or run \`ollama serve\` in a terminal.
3. Pull the chat and embedding models:

\`\`\`powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
\`\`\`

Check that both models are installed:

\`\`\`powershell
ollama list
\`\`\`

### 3. Create a virtual environment and install dependencies

Run these commands from the repository root:

\`\`\`powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

If PowerShell blocks activation scripts, use Command Prompt instead:

\`\`\`cmd
.venv\Scripts\activate.bat
\`\`\`

## Usage

### Option A: Ingest PDFs from the local folder

1. Place text-based PDF files in \`docs/\`.
2. Check Ollama and the required models:

\`\`\`powershell
python ingest.py --check-only
\`\`\`

3. Ingest the PDFs:

\`\`\`powershell
python ingest.py
\`\`\`

Useful options:

- \`python ingest.py --chunk-size 800 --chunk-overlap 150\` — override chunking settings.
- \`python ingest.py --force\` — re-ingest files even when their SHA-256 hash is already stored.

### Option B: Launch the Streamlit application

\`\`\`powershell
streamlit run app.py
\`\`\`

Open the local URL shown in the terminal (typically [http://localhost:8501](http://localhost:8501)).

1. Check **System & Settings** in the sidebar. Ollama and the selected chat and embedding models must be ready.
2. Upload one or more PDFs under **Upload Documents**, then click **Ingest Uploaded PDFs**. Alternatively, put PDFs in \`docs/\` and click **Sync Local docs/ Folder**.
3. Ask a question in the chat box.
4. Review the **Sources** line and expand **View Retrieved Excerpts** to inspect the evidence.
5. Use **Document Library** to review indexed files or remove a document from the vector index.

## Configuration

Default settings are defined in \`config.py\` and can be adjusted in the sidebar.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| Chat model | \`qwen2.5:3b\` | Local Ollama model used to generate answers |
| Embedding model | \`nomic-embed-text\` | Local model used to embed chunks and questions |
| Chunk size | \`1000\` | Maximum characters per chunk |
| Chunk overlap | \`200\` | Characters shared between neighboring chunks |
| \`top_k\` | \`4\` | Number of retrieved chunks per question |
| Temperature | \`0.1\` | Generation temperature |
| Ollama URL | \`http://127.0.0.1:11434\` | Local Ollama API endpoint |

## Running Automated Tests

Run the unit and integration test suite:

\`\`\`powershell
pytest tests/ -v
\`\`\`

The tests cover PDF loading edge cases, chunk metadata, vector-store persistence, SHA-256 deduplication, document removal, prompt-injection guards, Ollama health handling, and evaluation exports. The tests use injected deterministic embeddings and a fake chat model for offline pipeline checks; they do not require a running Ollama instance for those mocked paths.

## Evaluation

After Ollama is running and the sample PDFs have been ingested, run:

\`\`\`powershell
python -m src.evaluator
\`\`\`

Optional arguments:

- \`--eval-file evaluation/test_questions.json\`
- \`--output exports/my_eval.csv\`
- \`--top-k 4\`

The current evaluation file contains 22 cases: 14 answerable and 8 unanswerable.

**Metrics reported:**

- **Retrieval hit rate:** For answerable questions, the fraction where a retrieved chunk matches an expected source filename and page.
- **Refusal accuracy:** Whether answerable questions receive answers and unanswerable questions receive a refusal.
- **Unanswerable refusal rate:** The fraction of unanswerable cases correctly refused.
- **Keyword recall and token F1:** Lexical overlap between generated answers and expected terms or reference answers.
- **Lexical pass rate:** The fraction of cases meeting the evaluator's deterministic pass rules.

> **Evaluation note:** Keyword recall, token F1, and lexical pass are transparent lexical heuristics. They are not semantic ground-truth measurements or LLM-judge evaluations.

Results are exported to \`exports/evaluation_results_<timestamp>.csv\`.

## Example Questions

The included sample PDFs (\`sample_rag_architecture.pdf\` and \`sample_acme_handbook.pdf\`) can be used to try questions such as:

| Question | Expected behavior |
| :--- | :--- |
| What is the default chat model? | Answer \`qwen2.5:3b\`, with a citation to the architecture sample. |
| What are the default chunk size and overlap? | Answer 1,000 characters and 200 characters, with a source citation. |
| What is the one-time home-office ergonomics stipend? | Answer INR 35,000 within the first 90 days, citing the handbook sample. |
| Does Aurora Research Labs offer pet insurance? | Refuse: \`I don't know based on the provided documents.\` |

## Troubleshooting

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| Cannot connect to Ollama at \`http://127.0.0.1:11434\` | Ollama is not installed or its service is stopped. | Install Ollama and start the desktop app or run \`ollama serve\`. |
| Missing \`qwen2.5:3b\` or \`nomic-embed-text\` | Required model is not installed locally. | Run \`ollama pull qwen2.5:3b\` and \`ollama pull nomic-embed-text\`. |
| Scanned or image-only PDFs require OCR | The PDF has no extractable text layer. | Preprocess it with an offline OCR tool such as Tesseract or OCRmyPDF. Built-in OCR is not currently included. |
| PDF is password-protected | The file is encrypted. | Unlock/decrypt the PDF before uploading. |
| First query is slow | Ollama may need to load the model into RAM/VRAM. | Allow the first model load to finish; later queries may be faster. |

## Limitations & Future Improvements

**Current limitations:**

- **No built-in OCR:** Image-only/scanned PDFs require external OCR preprocessing.
- **Single-turn retrieval:** Follow-up questions are embedded as standalone questions; conversational query rewriting is not implemented.
- **Lexical evaluation:** Automated answer scoring uses keyword/token overlap rather than semantic grading.
- **PDF-only ingestion:** Current document loading supports PDF files.

**Possible future improvements:**

- Offline OCR fallback for scanned PDFs.
- Hybrid BM25 and dense retrieval with cross-encoder reranking.
- DOCX, Markdown, and TXT document support.
- Conversational query condensation for follow-up questions.

---

<div align="center">

**Private by design. Local by default. Grounded in your documents.**

</div>
