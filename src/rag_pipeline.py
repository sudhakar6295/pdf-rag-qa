import os
import anthropic
import chromadb
from chromadb.utils import embedding_functions
import fitz  # PyMuPDF
from pathlib import Path
from typing import Optional
import hashlib
import re


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
CONFIDENCE_THRESHOLD = 0.35
EMBED_MODEL = "text-embedding-3-small"


class PDFProcessor:
    """Extracts and chunks text from PDF files with layout awareness."""

    def extract_text(self, pdf_path: str) -> list[dict]:
        """Extract text page by page, preserving page numbers."""
        doc = fitz.open(pdf_path)
        pages = []
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            text = self._clean_text(text)
            if text.strip():
                pages.append({"page": page_num, "text": text})
        doc.close()
        return pages

    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def chunk_pages(self, pages: list[dict], source_file: str) -> list[dict]:
        """Chunk pages into overlapping segments with metadata."""
        chunks = []
        for page in pages:
            text = page["text"]
            words = text.split()
            start = 0
            chunk_idx = 0
            while start < len(words):
                end = min(start + CHUNK_SIZE, len(words))
                chunk_text = " ".join(words[start:end])
                chunk_id = hashlib.md5(
                    f"{source_file}-p{page['page']}-c{chunk_idx}".encode()
                ).hexdigest()
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source": Path(source_file).name,
                        "page": page["page"],
                        "chunk_index": chunk_idx,
                    }
                })
                start += CHUNK_SIZE - CHUNK_OVERLAP
                chunk_idx += 1
        return chunks


class VectorStore:
    """ChromaDB vector store with OpenAI embeddings."""

    def __init__(self, collection_name: str = "pdf_documents", persist_dir: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.environ["OPENAI_API_KEY"],
            model_name=EMBED_MODEL,
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> int:
        """Add chunks to the vector store, skipping duplicates."""
        existing_ids = set(self.collection.get()["ids"])
        new_chunks = [c for c in chunks if c["id"] not in existing_ids]
        if not new_chunks:
            return 0
        self.collection.add(
            ids=[c["id"] for c in new_chunks],
            documents=[c["text"] for c in new_chunks],
            metadatas=[c["metadata"] for c in new_chunks],
        )
        return len(new_chunks)

    def query(self, query_text: str, top_k: int = TOP_K) -> list[dict]:
        """Query vector store and return ranked results with scores."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1 - dist  # cosine distance → similarity
            retrieved.append({
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "similarity": round(similarity, 4),
            })
        return retrieved

    def get_document_count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[str]:
        if self.collection.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted(set(m["source"] for m in all_meta))

    def delete_source(self, source_name: str):
        all_data = self.collection.get(include=["metadatas"])
        ids_to_delete = [
            id_ for id_, meta in zip(all_data["ids"], all_data["metadatas"])
            if meta["source"] == source_name
        ]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)


class RAGPipeline:
    """
    Full RAG pipeline: ingest PDFs → retrieve relevant chunks → generate
    grounded answers using Claude API with source citations.
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.processor = PDFProcessor()
        self.store = VectorStore(persist_dir=persist_dir)
        self.claude = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def ingest(self, pdf_path: str) -> dict:
        """Process and index a PDF file."""
        pages = self.processor.extract_text(pdf_path)
        chunks = self.processor.chunk_pages(pages, pdf_path)
        added = self.store.add_chunks(chunks)
        return {
            "file": Path(pdf_path).name,
            "pages": len(pages),
            "chunks_added": added,
            "total_chunks": len(chunks),
        }

    def query(self, question: str) -> dict:
        """
        Query the RAG pipeline.
        Returns answer, sources, confidence, and escalation flag.
        """
        if self.store.get_document_count() == 0:
            return {
                "answer": "No documents have been ingested yet. Please upload PDFs first.",
                "sources": [],
                "confidence": 0.0,
                "escalate": True,
                "retrieved_chunks": [],
            }

        retrieved = self.store.query(question, top_k=TOP_K)

        top_score = retrieved[0]["similarity"] if retrieved else 0.0
        confidence = round(top_score, 2)
        escalate = confidence < CONFIDENCE_THRESHOLD

        if escalate:
            return {
                "answer": (
                    "I could not find sufficiently relevant information in the "
                    "indexed documents to answer this question confidently. "
                    "Please consult the original documents or a subject matter expert."
                ),
                "sources": [],
                "confidence": confidence,
                "escalate": True,
                "retrieved_chunks": retrieved,
            }

        context_block = self._build_context(retrieved)

        prompt = f"""You are a precise document analyst. Answer the user's question using ONLY the information provided in the context below.

Rules you must follow:
1. Base your answer strictly on the provided context — do not use any outside knowledge.
2. If the context does not contain enough information, say "The documents do not contain sufficient information to answer this."
3. Cite your sources using [Source: filename, Page X] inline after each claim.
4. Be concise and factual. Do not speculate or infer beyond what is written.

CONTEXT:
{context_block}

QUESTION:
{question}

ANSWER:"""

        response = self.claude.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )

        answer = response.content[0].text.strip()
        sources = self._deduplicate_sources(retrieved)

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "escalate": False,
            "retrieved_chunks": retrieved,
        }

    def _build_context(self, chunks: list[dict]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Source: {chunk['source']}, Page {chunk['page']} "
                f"(relevance: {chunk['similarity']})\n{chunk['text']}"
            )
        return "\n\n---\n\n".join(parts)

    def _deduplicate_sources(self, chunks: list[dict]) -> list[dict]:
        seen = set()
        sources = []
        for chunk in chunks:
            key = (chunk["source"], chunk["page"])
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": chunk["source"],
                    "page": chunk["page"],
                    "relevance": chunk["similarity"],
                })
        return sources
