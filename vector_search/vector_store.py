"""
Date: 2024-12-19
Goal: Vector semantic search engine
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStore

from vector_search.config import config
from vector_search.embedding_generator import EmbeddingGenerator
from vector_search.exceptions import VectorDatabaseError

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Vector database manager."""
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        persist_directory: Optional[Path] = None,
        db_type: Optional[str] = None,
    ) -> None:
        """
        Initialize the vector database manager.
        
        Args:
            embedding_generator: Embedding generator
            persist_directory: Persistence directory
            db_type: Database type ("chroma" or "faiss")
        """
        self.embedding_generator = embedding_generator
        self.db_type = db_type or config.VECTOR_DB_TYPE
        self.persist_directory = persist_directory or Path(config.VECTOR_DB_DIR)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.vector_store: Optional[VectorStore] = None
        self.collection_name = config.COLLECTION_NAME
        
        logger.info(
            f"VectorStoreManager initialized: type={self.db_type}, "
            f"directory={self.persist_directory}"
        )
    
    def _create_vector_store(self) -> VectorStore:
        """
        Create a new vector database instance.
        
        Returns:
            VectorStore instance
            
        Raises:
            VectorDatabaseError: If creation fails
        """
        try:
            if self.db_type == "chroma":
                return Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embedding_generator.embeddings,
                    persist_directory=str(self.persist_directory),
                )
            elif self.db_type == "faiss":
                return FAISS.from_texts(
                    [""],
                    self.embedding_generator.embeddings,
                )
            else:
                raise VectorDatabaseError(
                    f"Unsupported database type: {self.db_type}"
                )
        except Exception as e:
            raise VectorDatabaseError(
                f"Error creating vector database: {str(e)}"
            ) from e
    
    def load_or_create(self) -> None:
        """
        Load an existing database or create a new one.
        
        Raises:
            VectorDatabaseError: If loading/creation fails
        """
        try:
            if self.db_type == "chroma":
                # Chroma can automatically load from directory
                self.vector_store = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embedding_generator.embeddings,
                    persist_directory=str(self.persist_directory),
                )
                logger.info("Chroma vector database loaded/created")
            elif self.db_type == "faiss":
                # FAISS requires explicit loading
                faiss_path = self.persist_directory / "faiss_index"
                if faiss_path.exists():
                    self.vector_store = FAISS.load_local(
                        str(faiss_path),
                        self.embedding_generator.embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    logger.info("FAISS vector database loaded")
                else:
                    # Create empty database
                    self.vector_store = FAISS.from_texts(
                        [""],
                        self.embedding_generator.embeddings,
                    )
                    logger.info("FAISS vector database created")
            else:
                raise VectorDatabaseError(
                    f"Unsupported database type: {self.db_type}"
                )
        except Exception as e:
            raise VectorDatabaseError(
                f"Error loading/creating database: {str(e)}"
            ) from e
    
    def add_documents(
        self, documents: List[Document], batch_size: Optional[int] = None
    ) -> List[str]:
        """
        Add documents to the vector database.
        
        Args:
            documents: List of documents to add
            batch_size: Batch size for adding (default: config.BATCH_SIZE)
            
        Returns:
            List of IDs of added documents
            
        Raises:
            VectorDatabaseError: If addition fails
        """
        if not documents:
            return []
        
        if self.vector_store is None:
            self.load_or_create()
        
        # Use config batch size if not specified
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        
        try:
            logger.info(
                f"Adding {len(documents)} documents to vector database "
                f"(batch_size={batch_size})"
            )
            
            all_ids: List[str] = []
            num_batches = (len(documents) + batch_size - 1) // batch_size
            
            # Process in batches to avoid ChromaDB limits
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                batch_num = (i // batch_size) + 1
                
                logger.info(
                    f"Adding batch {batch_num}/{num_batches} "
                    f"({len(batch)} documents)"
                )
                
                try:
                    batch_ids = self.vector_store.add_documents(batch)
                    all_ids.extend(batch_ids)
                    
                    # ChromaDB persists automatically when persist_directory is provided
                    # No need to call persist() explicitly
                    
                except ValueError as e:
                    # If batch size error, try with smaller batch
                    if "batch size" in str(e).lower() or "max batch" in str(e).lower():
                        logger.warning(
                            f"Batch too large, splitting into smaller batches: {e}"
                        )
                        # Split current batch in half
                        mid = len(batch) // 2
                        if mid > 0:
                            # Process first half
                            ids1 = self.vector_store.add_documents(batch[:mid])
                            all_ids.extend(ids1)
                            
                            # Process second half
                            ids2 = self.vector_store.add_documents(batch[mid:])
                            all_ids.extend(ids2)
                            
                            # ChromaDB persists automatically
                        else:
                            raise VectorDatabaseError(
                                f"Unable to add documents: {e}"
                            ) from e
                    else:
                        raise
            
            # Final save
            # ChromaDB persists automatically when persist_directory is provided
            # No need to call persist() explicitly
            if self.db_type == "faiss":
                if isinstance(self.vector_store, FAISS):
                    faiss_path = self.persist_directory / "faiss_index"
                    self.vector_store.save_local(str(faiss_path))
            
            logger.info(f"{len(all_ids)} documents added successfully")
            return all_ids
            
        except Exception as e:
            raise VectorDatabaseError(
                f"Error adding documents: {str(e)}"
            ) from e
    
    def search(
        self,
        query: str,
        k: int = config.TOP_K_RESULTS,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of similar documents
            
        Raises:
            VectorDatabaseError: If search fails
        """
        if self.vector_store is None:
            raise VectorDatabaseError(
                "Vector database not initialized. Call load_or_create() first."
            )
        
        try:
            logger.info(f"Search: '{query}' (k={k})")
            results = self.vector_store.similarity_search(
                query, k=k, filter=filter_dict
            )
            logger.info(f"{len(results)} results found")
            return results
        except Exception as e:
            raise VectorDatabaseError(
                f"Error during search: {str(e)}"
            ) from e
    
    def search_with_scores(
        self,
        query: str,
        k: int = config.TOP_K_RESULTS,
        filter_dict: Optional[Dict[str, Any]] = None,
        score_threshold: float = config.SIMILARITY_THRESHOLD,
    ) -> List[Tuple[Document, float]]:
        """
        Search with similarity scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional metadata filters
            score_threshold: Minimum similarity threshold
            
        Returns:
            List of tuples (document, score)
            
        Raises:
            VectorDatabaseError: If search fails
        """
        if self.vector_store is None:
            raise VectorDatabaseError(
                "Vector database not initialized. Call load_or_create() first."
            )
        
        try:
            logger.info(
                f"Search with scores: '{query}' (k={k}, threshold={score_threshold})"
            )
            results = self.vector_store.similarity_search_with_score(
                query, k=k, filter=filter_dict
            )
            
            # Filter by similarity threshold
            # Note: Scores can be distances (smaller = more similar)
            # or similarities (larger = more similar) depending on the database used
            filtered_results = [
                (doc, score) for doc, score in results if score >= score_threshold
            ]
            
            logger.info(
                f"{len(filtered_results)}/{len(results)} results after filtering"
            )
            return filtered_results
        except Exception as e:
            raise VectorDatabaseError(
                f"Error during search with scores: {str(e)}"
            ) from e
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector database.
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            "db_type": self.db_type,
            "collection_name": self.collection_name,
            "persist_directory": str(self.persist_directory),
            "initialized": self.vector_store is not None,
        }
        
        if self.vector_store is not None:
            try:
                # Try to get document count
                if hasattr(self.vector_store, "_collection"):
                    collection = self.vector_store._collection
                    if hasattr(collection, "count"):
                        stats["document_count"] = collection.count()
            except Exception:
                stats["document_count"] = "unknown"
        
        return stats
