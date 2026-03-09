"""
Date: 2024-12-19
Goal: LLM integration for generating contextualized answers
"""

import logging
from typing import List, Optional, Dict, Any
import socket

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from vector_search.config import config
from vector_search.exceptions import LLMError

logger = logging.getLogger(__name__)


def check_ollama_available(base_url: str = "http://localhost:11434", timeout: int = 2) -> bool:
    """
    Check if Ollama is accessible.
    
    Args:
        base_url: Ollama base URL
        timeout: Timeout in seconds
        
    Returns:
        True if Ollama is accessible, False otherwise
    """
    try:
        from urllib.parse import urlparse
        parsed = urlparse(base_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or 11434
        
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception:
        return False


class LLMIntegration:
    """Class for integrating an LLM and generating contextualized answers."""
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_local: bool = False,
    ) -> None:
        """
        Initialize LLM integration.
        
        Args:
            model_name: LLM model name
            temperature: Temperature for generation
            max_tokens: Maximum number of tokens
            use_local: Use a local model (Ollama) if True
        """
        self.model_name = model_name or config.LLM_MODEL
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        self.max_tokens = max_tokens or config.LLM_MAX_TOKENS
        self.use_local = use_local
        
        try:
            if use_local:
                # Check if Ollama is available
                if not check_ollama_available():
                    logger.warning(
                        "Ollama is not accessible. "
                        "Make sure Ollama is started (http://localhost:11434). "
                        "LLM answer generation will not work."
                    )
                    # Still create instance to avoid initialization errors
                    # Error will be handled on call
                    self.llm = ChatOllama(
                        model="llama3.2",
                        temperature=self.temperature,
                    )
                    self._ollama_available = False
                else:
                    self.llm = ChatOllama(
                        model="llama3.2",
                        temperature=self.temperature,
                    )
                    self._ollama_available = True
                    logger.info("Local LLM (Ollama) initialized")
            else:
                self._ollama_available = True
                if not config.OPENAI_API_KEY:
                    raise LLMError(
                        "OPENAI_API_KEY not defined for OpenAI LLM"
                    )
                self.llm = ChatOpenAI(
                    model_name=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    openai_api_key=config.OPENAI_API_KEY,
                )
                self._ollama_available = True  # Not used for OpenAI but initialized for consistency
                logger.info(f"OpenAI LLM initialized: {self.model_name}")
        except Exception as e:
            raise LLMError(
                f"Error initializing LLM: {str(e)}"
            ) from e
        
        # Initialize _ollama_available if not already done (safety)
        if not hasattr(self, '_ollama_available'):
            self._ollama_available = True
    
    def _format_context(self, documents: List[Document]) -> str:
        """
        Format documents as context for the prompt.
        
        Args:
            documents: List of documents
            
        Returns:
            Formatted context
        """
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content
            context_parts.append(f"[Document {i} - Source: {source}]\n{content}\n")
        return "\n---\n".join(context_parts)
    
    def generate_answer(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Generate a contextualized answer from documents.
        
        Args:
            query: User question
            context_documents: Relevant documents for context
            system_prompt: Custom system prompt
            
        Returns:
            Generated answer
            
        Raises:
            LLMError: If generation fails
        """
        if not context_documents:
            raise LLMError("No context documents provided")
        
        try:
            # Check if Ollama is available (for local LLM)
            if self.use_local and not check_ollama_available():
                raise LLMError(
                    "Ollama is not accessible. "
                    "Please start Ollama or use OpenAI. "
                    "To start Ollama: https://ollama.ai"
                )
            
            # Format context
            context = self._format_context(context_documents)
            
            # Create prompt
            default_system_prompt = (
                "You are an expert assistant in document search. "
                "Answer the user's question based solely on the documents provided in the context. "
                "If the information is not in the context, say so clearly. "
                "Cite sources when relevant."
            )
            
            system_prompt_final = system_prompt or default_system_prompt
            
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", system_prompt_final),
                ("human", "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"),
            ])
            
            # Create chain
            chain = (
                {"context": lambda x: context, "query": RunnablePassthrough()}
                | prompt_template
                | self.llm
                | StrOutputParser()
            )
            
            logger.info(f"Generating answer for: '{query}'")
            answer = chain.invoke(query)
            logger.info("Answer generated successfully")
            
            return answer
            
        except ConnectionError as e:
            error_msg = str(e)
            if "10061" in error_msg or "refused" in error_msg.lower():
                raise LLMError(
                    "Unable to connect to Ollama. "
                    "Please start Ollama (https://ollama.ai) or configure OpenAI. "
                    "To start Ollama: open a terminal and type 'ollama serve'"
                ) from e
            raise LLMError(
                f"Connection error during answer generation: {str(e)}"
            ) from e
        except Exception as e:
            error_msg = str(e)
            if "10061" in error_msg or "refused" in error_msg.lower() or "connection" in error_msg.lower():
                raise LLMError(
                    "Unable to connect to LLM. "
                    "If using Ollama, make sure it is started. "
                    "Otherwise, configure OpenAI with your API key."
                ) from e
            raise LLMError(
                f"Error generating answer: {str(e)}"
            ) from e
    
    def generate_summary(
        self,
        documents: List[Document],
        max_length: int = 500,
    ) -> str:
        """
        Generate a summary of a set of documents.
        
        Args:
            documents: Documents to summarize
            max_length: Maximum summary length
            
        Returns:
            Generated summary
            
        Raises:
            LLMError: If generation fails
        """
        if not documents:
            raise LLMError("No documents to summarize")
        
        try:
            context = self._format_context(documents)
            
            prompt_template = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are an expert in document synthesis. "
                    f"Generate a concise summary (maximum {max_length} words) "
                    "of the provided documents, highlighting key points.",
                ),
                ("human", "Documents:\n{context}\n\nSummary:"),
            ])
            
            chain = prompt_template | self.llm | StrOutputParser()
            
            logger.info(f"Generating summary for {len(documents)} documents")
            summary = chain.invoke({"context": context})
            logger.info("Summary generated successfully")
            
            return summary
            
        except Exception as e:
            raise LLMError(
                f"Error generating summary: {str(e)}"
            ) from e
