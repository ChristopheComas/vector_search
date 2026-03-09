"""
Date: 2024-12-19
Goal: Example usage of vectorized document search tool
"""

import logging
from pathlib import Path

from vector_search import VectorSearchEngine

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Example usage of the search engine."""
    
    print("=" * 60)
    print("Example Usage - Vectorized Document Search")
    print("=" * 60)
    
    # Initialize search engine
    print("\n1. Initializing search engine...")
    engine = VectorSearchEngine(
        use_openai_embeddings=False,  # Use HuggingFace (local)
        use_local_llm=True,  # Use Ollama (local)
    )
    print("✅ Engine initialized")
    
    # Index text documents
    print("\n2. Indexing documents...")
    sample_texts = [
        """
        Vector search is an information retrieval technique that uses
        vector representations (embeddings) of documents and queries to
        find similar documents. This approach captures semantic similarity
        between texts, not just exact keyword matching.
        """,
        """
        Embeddings are numerical representations of text as high-dimensional
        vectors. They capture the semantic meaning of words and phrases,
        allowing models to understand relationships between different concepts.
        Models like Word2Vec, BERT, and GPT generate quality embeddings.
        """,
        """
        LangChain is a Python library for building applications with language
        models. It provides abstractions for processing chains, agents, memory,
        and integration with various vector databases.
        """,
        """
        Vector databases like ChromaDB and FAISS allow efficient storage and
        search in large collections of embeddings. They use similarity search
        algorithms to quickly find the closest vectors to a given query.
        """,
    ]
    
    num_docs = engine.index_documents(texts=sample_texts)
    print(f"✅ {num_docs} documents indexed")
    
    # Display statistics
    print("\n3. Vector database statistics:")
    stats = engine.get_stats()
    print(f"   - Database type: {stats['vector_store']['db_type']}")
    print(f"   - Embedding model: {stats['embedding_model']}")
    print(f"   - LLM model: {stats['llm_model']}")
    
    # Perform searches
    print("\n4. Searches:")
    
    queries = [
        "What is vector search?",
        "How do embeddings work?",
        "What is LangChain?",
    ]
    
    for query in queries:
        print(f"\n   Query: '{query}'")
        print("   " + "-" * 50)
        
        results = engine.search(
            query=query,
            k=2,
            generate_answer=True,
        )
        
        print(f"   📊 {results['num_results']} documents found")
        
        if results.get("answer"):
            print(f"   💡 Answer: {results['answer'][:200]}...")
        
        if results.get("sources"):
            print(f"   📚 Sources: {len(results['sources'])} document(s)")
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
