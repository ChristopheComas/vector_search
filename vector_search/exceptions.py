"""
Date: 2024-12-19
Goal: Custom exceptions for vectorized document search tool
"""


class VectorSearchError(Exception):
    """Base exception for vector search errors."""
    pass


class DocumentProcessingError(VectorSearchError):
    """Error during document processing."""
    pass


class EmbeddingGenerationError(VectorSearchError):
    """Error during embedding generation."""
    pass


class VectorDatabaseError(VectorSearchError):
    """Error related to vector database."""
    pass


class LLMError(VectorSearchError):
    """Error related to LLM model."""
    pass


class ConfigurationError(VectorSearchError):
    """Configuration error."""
    pass
