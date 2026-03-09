"""
Date: 2024-12-19
Goal: Unit tests for DocumentProcessor module
"""

import pytest
from pathlib import Path
from tempfile import TemporaryDirectory
import os

from vector_search.document_processor import DocumentProcessor
from vector_search.exceptions import DocumentProcessingError


class TestDocumentProcessor:
    """Tests for DocumentProcessor."""
    
    def test_init_valid(self) -> None:
        """Test valid initialization."""
        processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
        assert processor.chunk_size == 500
        assert processor.chunk_overlap == 100
    
    def test_init_invalid_chunk_size(self) -> None:
        """Test initialization with invalid chunk_size."""
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            DocumentProcessor(chunk_size=0)
    
    def test_init_invalid_overlap(self) -> None:
        """Test initialization with invalid overlap."""
        with pytest.raises(ValueError, match="chunk_overlap cannot be negative"):
            DocumentProcessor(chunk_overlap=-1)
    
    def test_init_overlap_too_large(self) -> None:
        """Test initialization with overlap too large."""
        with pytest.raises(ValueError, match="chunk_overlap must be less"):
            DocumentProcessor(chunk_size=500, chunk_overlap=500)
    
    def test_process_text(self) -> None:
        """Test raw text processing."""
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        text = "A" * 250  # Text longer than chunk_size
        
        chunks = processor.process_text(text)
        assert len(chunks) > 1  # Should be chunked
        assert all(chunk.page_content for chunk in chunks)
    
    def test_process_text_with_metadata(self) -> None:
        """Test text processing with metadata."""
        processor = DocumentProcessor()
        text = "Test content"
        metadata = {"source": "test.txt", "author": "test"}
        
        chunks = processor.process_text(text, metadata)
        assert len(chunks) > 0
        assert chunks[0].metadata == metadata
    
    def test_process_nonexistent_file(self) -> None:
        """Test processing a nonexistent file."""
        processor = DocumentProcessor()
        fake_path = Path("/nonexistent/file.txt")
        
        with pytest.raises(DocumentProcessingError):
            processor.process_file(fake_path)
    
    def test_process_text_file(self) -> None:
        """Test processing a text file."""
        processor = DocumentProcessor(chunk_size=50)
        
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("This is a test file with some content.")
            
            chunks = processor.process_file(test_file)
            assert len(chunks) > 0
            assert all("test.txt" in chunk.metadata.get("filename", "") for chunk in chunks)
