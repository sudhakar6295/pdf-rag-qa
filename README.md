# PDF Document Q&A — RAG Pipeline

A production-ready Retrieval-Augmented Generation (RAG) system for querying engineering drawings, legal contracts, and technical manuals. Every answer is grounded in source documents with page-level citations — no hallucinations.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)
![Claude](https://img.shields.io/badge/LLM-Claude%20API-purple)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## What It Does

Upload any PDF → ask questions in plain English → get answers with source citations and a confidence score.

Built specifically for documents where accuracy is non-negotiable: engineering spec sheets, legal contracts, compliance manuals, technical datasheets.

---

## Architecture

```
PDF Upload
    │
    ▼
PDFProcessor (PyMuPDF)
    │  Layout-aware text extraction + overlapping chunking
    ▼
VectorStore (ChromaDB + OpenAI Embeddings)
    │  Persistent cosine similarity index
    ▼
Retriever (top-k semantic search)
    │  Similarity threshold gate → escalate if below 0.35
    ▼
Claude API (claude-sonnet)
    │  Strict grounded generation — context only, no outside knowledge
    ▼
Answer + Source Citations + Confidence Score
```

---

## Key Features

| Feature | Detail |
|---|---|
| **Source citations** | Every claim cites filename + page number |
| **Confidence scoring** | Cosine similarity score shown per answer |
| **Escalation flag** | Auto-flags low-confidence queries for human review |
| **Duplicate prevention** | MD5 hash per chunk — re-uploading same PDF skips existing chunks |
| **Layout-aware chunking** | PyMuPDF preserves page boundaries; overlapping chunks prevent context splits |
| **Persistent index** | ChromaDB persists to disk — survives restarts |
| **Multi-document** | Index multiple PDFs, query across all simultaneously |

---

## How Hallucinations Are Prevented

1. **Retrieval gate** — if top similarity score < 0.35, the system refuses to answer and escalates instead of guessing
2. **Strict prompt** — Claude is instructed to answer only from provided context; any outside knowledge is explicitly forbidden
3. **Source-grounded generation** — context chunks are passed verbatim; Claude cannot fabricate page numbers or document names
4. **Inline citations** — every claim is tagged `[Source: filename, Page X]` making verification trivial

### Where It Can Still Fail

- **Scanned PDFs without OCR** — PyMuPDF extracts no text from image-only pages; use OCR preprocessing first
- **Complex table layouts** — values spanning merged cells may chunk incorrectly; flagged for future fix with table-aware parsing
- **Conflicting information** — if two documents contradict each other, the model picks the higher-ranked chunk without flagging the conflict

---

## Setup

```bash
# 1. Clone and install
git clone https://github.com/yourusername/pdf-rag-qa.git
cd pdf-rag-qa
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your ANTHROPIC_API_KEY and OPENAI_API_KEY to .env

# 3. Run
streamlit run app.py
```

---

## Project Structure

```
pdf-rag-qa/
├── app.py                  # Streamlit UI
├── src/
│   └── rag_pipeline.py     # PDFProcessor + VectorStore + RAGPipeline
├── tests/
│   └── test_pipeline.py    # Unit tests
├── chroma_db/              # Persistent vector store (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF Parsing | PyMuPDF (fitz) |
| Vector Store | ChromaDB (persistent, cosine similarity) |
| Embeddings | OpenAI text-embedding-3-small |
| LLM | Anthropic Claude (claude-sonnet) |
| UI | Streamlit |
| Language | Python 3.11+ |

---

## Built By

Janaranjani P. — Python Developer specialising in RAG pipelines, document automation, and backend systems.
[Upwork Profile](https://www.upwork.com/freelancers/janaranjani)
