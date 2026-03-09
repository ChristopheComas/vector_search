"""
Date: 2024-12-19
Goal: Module for generating embeddings for documents
"""

import logging
from typing import List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from vector_search.config import config
from vector_search.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Class for generating document embeddings."""
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        use_openai: bool = False,
    ) -> None:
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of embedding model (default: config)
            use_openai: Use OpenAI Embeddings if True
        """
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.use_openai = use_openai
        
        try:
            if use_openai:
                if not config.OPENAI_API_KEY:
                    raise EmbeddingGenerationError(
                        "OPENAI_API_KEY not defined for OpenAI Embeddings"
                    )
                self.embeddings: Embeddings = OpenAIEmbeddings(
                    model="text-embedding-ada-002",
                    openai_api_key=config.OPENAI_API_KEY,
                )
                logger.info("OpenAI Embeddings initialized")
            else:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=self.model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
                logger.info(f"HuggingFace Embeddings initialized: {self.model_name}")
        except Exception as e:
            raise EmbeddingGenerationError(
                f"Error initializing embeddings: {str(e)}"
            ) from e
    
    def generate_embeddings(
        self, texts: List[str], show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to encode
            show_progress: Show progress
            
        Returns:
            List of embeddings (vectors of floats)
            
        Raises:
            EmbeddingGenerationError: If generation fails
        """
        if not texts:
            return []
        
        try:
            logger.info(f"Generating {len(texts)} embeddings")
            embeddings = self.embeddings.embed_documents(texts)
            logger.info(f"Generation completed: {len(embeddings)} embeddings created")
            return embeddings
        except Exception as e:
            raise EmbeddingGenerationError(
                f"Error generating embeddings: {str(e)}"
            ) from e
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate an embedding for a search query.
        
        Args:
            query: Query text
            
        Returns:
            Embedding (vector of floats)
            
        Raises:
            EmbeddingGenerationError: If generation fails
        """
        try:
            embedding = self.embeddings.embed_query(query)
            return embedding
        except Exception as e:
            raise EmbeddingGenerationError(
                f"Error generating query embedding: {str(e)}"
            ) from e
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings.
        
        Returns:
            Embedding dimension
        """
        if self.use_openai:
            return 1536  # Fixed dimension for OpenAI ada-002
        else:
            return config.EMBEDDING_DIMENSION
