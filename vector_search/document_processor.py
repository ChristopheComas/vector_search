"""
Date: 2024-12-19
Goal: Module for processing and chunking technical documents
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document

from vector_search.config import config
from vector_search.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Class for structuring and chunking technical documents."""
    
    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ) -> None:
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of chunks in characters
            chunk_overlap: Overlap between chunks in characters
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        logger.info(
            f"DocumentProcessor initialized: chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate file hash for tracking."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _load_document(self, file_path: Path) -> List[Document]:
        """
        Load a document based on its type.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of LangChain documents
            
        Raises:
            DocumentProcessingError: If loading fails
        """
        suffix = file_path.suffix.lower()
        
        try:
            loader_map = {
                ".pdf": PyPDFLoader,
                ".txt": TextLoader,
                ".md": UnstructuredMarkdownLoader,
                ".csv": CSVLoader,
                ".doc": UnstructuredWordDocumentLoader,
                ".docx": UnstructuredWordDocumentLoader,
            }
            
            if suffix not in loader_map:
                raise DocumentProcessingError(
                    f"Unsupported file type: {suffix}. "
                    f"Supported types: {list(loader_map.keys())}"
                )
            
            loader_class = loader_map[suffix]
            loader = loader_class(str(file_path))
            documents = loader.load()
            
            logger.info(f"Document loaded: {file_path.name} ({len(documents)} pages)")
            return documents
            
        except Exception as e:
            raise DocumentProcessingError(
                f"Error loading {file_path}: {str(e)}"
            ) from e
    
    def _add_metadata(
        self, documents: List[Document], file_path: Path
    ) -> List[Document]:
        """
        Add metadata to documents.
        
        Args:
            documents: List of documents
            file_path: Source file path
            
        Returns:
            Documents with enriched metadata
        """
        file_hash = self._get_file_hash(file_path)
        
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "filename": file_path.name,
                "file_type": file_path.suffix.lower(),
                "file_hash": file_hash,
            })
        
        return documents
    
    def process_file(self, file_path: Path) -> List[Document]:
        """
        Process a file: load, structure, and chunk.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of document chunks
            
        Raises:
            DocumentProcessingError: If processing fails
        """
        if not file_path.exists():
            raise DocumentProcessingError(f"File not found: {file_path}")
        
        logger.info(f"Processing file: {file_path}")
        
        # Load the document
        documents = self._load_document(file_path)
        
        # Add metadata
        documents = self._add_metadata(documents, file_path)
        
        # Chunk the documents
        chunks = self.text_splitter.split_documents(documents)
        
        logger.info(
            f"Document chunked: {len(documents)} pages -> {len(chunks)} chunks"
        )
        
        return chunks
    
    def process_directory(self, directory: Path) -> List[Document]:
        """
        Process all files in a directory.
        
        Args:
            directory: Directory containing the files
            
        Returns:
            List of all document chunks
            
        Raises:
            DocumentProcessingError: If processing fails
        """
        if not directory.exists():
            raise DocumentProcessingError(f"Directory not found: {directory}")
        
        all_chunks: List[Document] = []
        supported_extensions = {".pdf", ".txt", ".md", ".csv", ".doc", ".docx"}
        
        logger.info(f"Processing directory: {directory}")
        
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    chunks = self.process_file(file_path)
                    all_chunks.extend(chunks)
                except DocumentProcessingError as e:
                    logger.warning(f"Error processing {file_path}: {e}")
                    continue
        
        logger.info(f"Processing completed: {len(all_chunks)} chunks total")
        return all_chunks
    
    def process_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """
        Process raw text directly.
        
        Args:
            text: Text to process
            metadata: Optional metadata
            
        Returns:
            List of document chunks
        """
        doc = Document(page_content=text, metadata=metadata or {})
        chunks = self.text_splitter.split_documents([doc])
        logger.info(f"Text processed: {len(chunks)} chunks generated")
        return chunks
