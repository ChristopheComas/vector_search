"""
Date: 2024-12-19
Goal: Complete search engine combining vector search and LLM
"""

import logging
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document

from vector_search.document_processor import DocumentProcessor
from vector_search.embedding_generator import EmbeddingGenerator
from vector_search.vector_store import VectorStoreManager
from vector_search.llm_integration import LLMIntegration
from vector_search.exceptions import VectorSearchError

logger = logging.getLogger(__name__)

class VectorSearchEngine:
    """Complete vectorized document search engine."""
    
    def __init__(
        self,
        use_openai_embeddings: bool = False,
        use_local_llm: bool = True,
        persist_directory: Optional[str] = None,
    ) -> None:
        """
        Initialize the search engine.
        
        Args:
            use_openai_embeddings: Use OpenAI for embeddings
            use_local_llm: Use a local LLM (Ollama)
            persist_directory: Vector database persistence directory
        """
        logger.info("Initializing vector search engine")
        
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.embedding_generator = EmbeddingGenerator(use_openai=use_openai_embeddings)
        self.vector_store = VectorStoreManager(
            embedding_generator=self.embedding_generator,
            persist_directory=persist_directory,
        )
        self.llm_integration = LLMIntegration(use_local=use_local_llm)
        
        # Load or create vector database
        self.vector_store.load_or_create()
        
        logger.info("Search engine initialized successfully")
    
    def index_documents(
        self,
        file_paths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        texts: Optional[List[str]] = None,
        metadata_list: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """
        Index documents into the vector database.
        
        Args:
            file_paths: List of file paths
            directory: Directory containing documents
            texts: List of raw texts
            metadata_list: Metadata for raw texts
            
        Returns:
            Number of indexed documents
            
        Raises:
            VectorSearchError: If indexing fails
        """
        all_documents: List[Document] = []
        
        try:
            # Process files
            if file_paths:
                from pathlib import Path
                for file_path in file_paths:
                    chunks = self.document_processor.process_file(Path(file_path))
                    all_documents.extend(chunks)
            
            # Process directory
            if directory:
                from pathlib import Path
                chunks = self.document_processor.process_directory(Path(directory))
                all_documents.extend(chunks)
            
            # Process raw texts
            if texts:
                for i, text in enumerate(texts):
                    metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
                    chunks = self.document_processor.process_text(text, metadata)
                    all_documents.extend(chunks)
            
            if not all_documents:
                logger.warning("No documents to index")
                return 0
            
            # Add to vector database
            self.vector_store.add_documents(all_documents)
            
            logger.info(f"{len(all_documents)} documents indexed successfully")
            return len(all_documents)
            
        except Exception as e:
            raise VectorSearchError(
                f"Error during indexing: {str(e)}"
            ) from e
    
    def search(
        self,
        query: str,
        k: int = 5,
        return_context: bool = True,
        generate_answer: bool = True,
    ) -> Dict[str, Any]:
        """
        Search the document database.
        
        Args:
            query: Search query
            k: Number of results to return
            return_context: Return context documents
            generate_answer: Generate LLM answer
            
        Returns:
            Dictionary containing results and answer
            
        Raises:
            VectorSearchError: If search fails
        """
        try:
            logger.info(f"Search: '{query}'")
            
            # Vector search
            documents = self.vector_store.search(query, k=k)
            
            result = {
                "query": query,
                "num_results": len(documents),
            }
            
            if return_context:
                result["documents"] = [
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                    }
                    for doc in documents
                ]
            
            # Generate LLM answer if requested
            if generate_answer and documents:
                try:
                    answer = self.llm_integration.generate_answer(query, documents)
                    result["answer"] = answer
                    result["sources"] = [
                        doc.metadata.get("source", "unknown") for doc in documents
                    ]
                except Exception as e:
                    logger.warning(f"Error generating answer: {e}")
                    result["answer"] = None
                    result["answer_error"] = str(e)
            else:
                result["answer"] = None
            
            return result
            
        except Exception as e:
            raise VectorSearchError(
                f"Error during search: {str(e)}"
            ) from e
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the search engine.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "vector_store": self.vector_store.get_stats(),
            "embedding_model": self.embedding_generator.model_name,
            "llm_model": self.llm_integration.model_name,
        }
