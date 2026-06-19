import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.rag_pipeline import PDFProcessor, RAGPipeline


class TestPDFProcessor:

    def test_clean_text_removes_extra_spaces(self):
        processor = PDFProcessor()
        result = processor._clean_text("hello   world\n\n\n\ntest")
        assert "   " not in result
        assert result.count("\n\n") <= 1

    def test_chunk_pages_produces_correct_metadata(self):
        processor = PDFProcessor()
        pages = [{"page": 1, "text": " ".join(["word"] * 1000)}]
        chunks = processor.chunk_pages(pages, "test.pdf")
        assert len(chunks) > 1
        assert all("source" in c["metadata"] for c in chunks)
        assert all("page" in c["metadata"] for c in chunks)
        assert all(c["metadata"]["source"] == "test.pdf" for c in chunks)

    def test_chunk_ids_are_unique(self):
        processor = PDFProcessor()
        pages = [
            {"page": 1, "text": " ".join(["word"] * 500)},
            {"page": 2, "text": " ".join(["word"] * 500)},
        ]
        chunks = processor.chunk_pages(pages, "test.pdf")
        ids = [c["id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_empty_page_is_skipped(self):
        processor = PDFProcessor()
        pages = [{"page": 1, "text": "   \n\n  "}]
        chunks = processor.chunk_pages(pages, "test.pdf")
        assert len(chunks) == 0 or all(c["text"].strip() for c in chunks)


class TestRAGPipelineQuery:

    def test_query_with_no_documents_returns_escalation(self):
        with patch("src.rag_pipeline.VectorStore") as MockStore:
            mock_store = MagicMock()
            mock_store.get_document_count.return_value = 0
            MockStore.return_value = mock_store

            with patch("src.rag_pipeline.anthropic.Anthropic"):
                pipeline = RAGPipeline(persist_dir=tempfile.mkdtemp())
                pipeline.store = mock_store
                result = pipeline.query("What is the tensile strength?")

        assert result["escalate"] is True
        assert result["confidence"] == 0.0
        assert result["sources"] == []

    def test_low_similarity_triggers_escalation(self):
        with patch("src.rag_pipeline.VectorStore") as MockStore:
            mock_store = MagicMock()
            mock_store.get_document_count.return_value = 10
            mock_store.query.return_value = [
                {"text": "irrelevant text", "source": "doc.pdf", "page": 1, "similarity": 0.15}
            ]
            MockStore.return_value = mock_store

            with patch("src.rag_pipeline.anthropic.Anthropic"):
                pipeline = RAGPipeline(persist_dir=tempfile.mkdtemp())
                pipeline.store = mock_store
                result = pipeline.query("Some question")

        assert result["escalate"] is True
        assert result["confidence"] < 0.35

    def test_high_similarity_returns_answer(self):
        mock_answer = "The tensile strength is 450 MPa [Source: spec.pdf, Page 3]."

        with patch("src.rag_pipeline.VectorStore") as MockStore, \
             patch("src.rag_pipeline.anthropic.Anthropic") as MockAnthropic:

            mock_store = MagicMock()
            mock_store.get_document_count.return_value = 10
            mock_store.query.return_value = [
                {"text": "Tensile strength: 450 MPa", "source": "spec.pdf", "page": 3, "similarity": 0.85}
            ]
            MockStore.return_value = mock_store

            mock_client = MagicMock()
            mock_client.messages.create.return_value = MagicMock(
                content=[MagicMock(text=mock_answer)]
            )
            MockAnthropic.return_value = mock_client

            pipeline = RAGPipeline(persist_dir=tempfile.mkdtemp())
            pipeline.store = mock_store
            pipeline.claude = mock_client
            result = pipeline.query("What is the tensile strength?")

        assert result["escalate"] is False
        assert result["answer"] == mock_answer
        assert len(result["sources"]) == 1
        assert result["sources"][0]["file"] == "spec.pdf"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
