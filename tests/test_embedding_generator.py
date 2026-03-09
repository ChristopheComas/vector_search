"""
Date: 2024-12-19
Goal: Unit tests for EmbeddingGenerator module
"""

import pytest

from vector_search.embedding_generator import EmbeddingGenerator
from vector_search.exceptions import EmbeddingGenerationError


class TestEmbeddingGenerator:
    """Tests for EmbeddingGenerator."""
    
    def test_init_huggingface(self) -> None:
        """Test initialization with HuggingFace."""
        generator = EmbeddingGenerator(use_openai=False)
        assert generator.model_name is not None
        assert not generator.use_openai
    
    def test_generate_embeddings(self) -> None:
        """Test embedding generation."""
        generator = EmbeddingGenerator(use_openai=False)
        texts = ["Hello world", "Test document"]
        
        embeddings = generator.generate_embeddings(texts)
        assert len(embeddings) == 2
        assert len(embeddings[0]) == generator.get_embedding_dimension()
    
    def test_generate_embeddings_empty(self) -> None:
        """Test generation with empty list."""
        generator = EmbeddingGenerator(use_openai=False)
        embeddings = generator.generate_embeddings([])
        assert embeddings == []
    
    def test_generate_query_embedding(self) -> None:
        """Test query embedding generation."""
        generator = EmbeddingGenerator(use_openai=False)
        query = "Test query"
        
        embedding = generator.generate_query_embedding(query)
        assert len(embedding) == generator.get_embedding_dimension()
        assert isinstance(embedding[0], float)
    
    def test_get_embedding_dimension(self) -> None:
        """Test dimension retrieval."""
        generator = EmbeddingGenerator(use_openai=False)
        dimension = generator.get_embedding_dimension()
        assert dimension > 0
        assert isinstance(dimension, int)
