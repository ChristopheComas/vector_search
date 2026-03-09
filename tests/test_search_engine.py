"""
Date: 2024-12-19
Goal: Unit tests for VectorSearchEngine module
"""

import pytest
from pathlib import Path
from tempfile import TemporaryDirectory

from vector_search import VectorSearchEngine, VectorSearchError


class TestVectorSearchEngine:
    """Tests for VectorSearchEngine."""
    
    def test_init(self) -> None:
        """Test initialization."""
        with TemporaryDirectory() as tmpdir:
            engine = VectorSearchEngine(
                use_local_llm=True,
                persist_directory=tmpdir,
            )
            assert engine is not None
            assert engine.document_processor is not None
            assert engine.embedding_generator is not None
            assert engine.vector_store is not None
    
    def test_index_texts(self) -> None:
        """Test text indexing."""
        with TemporaryDirectory() as tmpdir:
            engine = VectorSearchEngine(
                use_local_llm=True,
                persist_directory=tmpdir,
            )
            
            texts = [
                "Python is a programming language.",
                "Vector search uses embeddings.",
            ]
            
            num_docs = engine.index_documents(texts=texts)
            assert num_docs > 0
    
    def test_search(self) -> None:
        """Test search."""
        with TemporaryDirectory() as tmpdir:
            engine = VectorSearchEngine(
                use_local_llm=True,
                persist_directory=tmpdir,
            )
            
            # Index some documents
            texts = [
                "Python is a popular programming language.",
                "Vector search allows finding similar documents.",
                "Embeddings transform text into numerical vectors.",
            ]
            engine.index_documents(texts=texts)
            
            # Search
            results = engine.search("programming", k=2, generate_answer=False)
            assert results["num_results"] > 0
            assert "documents" in results
    
    def test_get_stats(self) -> None:
        """Test statistics retrieval."""
        with TemporaryDirectory() as tmpdir:
            engine = VectorSearchEngine(
                use_local_llm=True,
                persist_directory=tmpdir,
            )
            
            stats = engine.get_stats()
            assert "vector_store" in stats
            assert "embedding_model" in stats
            assert "llm_model" in stats
