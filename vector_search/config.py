"""
Date: 2024-12-19
Goal: Centralized configuration for vectorized document search tool
"""

import os
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
# Look for list.env in parent directory (project root) or current directory
import pathlib
env_path = pathlib.Path(__file__).parent.parent.parent / "list.env"
if not env_path.exists():
    env_path = pathlib.Path("list.env")
load_dotenv(str(env_path))


@dataclass
class Config:
    """Centralized configuration for vector search application."""
    
    # Paths
    DATA_DIR: str = "data"
    VECTOR_DB_DIR: str = "vector_db"
    UPLOAD_DIR: str = "uploads"
    
    # Chunking parameters
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Embedding parameters
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # Search parameters
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # LLM parameters
    LLM_MODEL: Optional[str] = os.getenv("LLM_MODEL", "gpt-4")
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 1000
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    
    # Vector database
    VECTOR_DB_TYPE: str = "chroma"  # Options: "chroma", "faiss"
    COLLECTION_NAME: str = "documents"
    BATCH_SIZE: int = 100  # Batch size for adding documents
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if self.CHUNK_SIZE <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if self.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative")
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        if not (0 <= self.SIMILARITY_THRESHOLD <= 1):
            raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1")
        if not (0 <= self.LLM_TEMPERATURE <= 2):
            raise ValueError("LLM_TEMPERATURE must be between 0 and 2")


# Global configuration instance
config = Config()
