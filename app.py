"""
Date: 2024-12-19
Goal: Streamlit application for vectorized document search tool
"""

import logging
import streamlit as st
from pathlib import Path
from typing import List, Optional
import os

from vector_search import VectorSearchEngine, VectorSearchError
from vector_search.config import config

# Logging configuration
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Streamlit page configuration
st.set_page_config(
    page_title="Vectorized Document Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session initialization
if "search_engine" not in st.session_state:
    try:
        use_openai = os.getenv("USE_OPENAI_EMBEDDINGS", "false").lower() == "true"
        use_local_llm = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
        st.session_state.search_engine = VectorSearchEngine(
            use_openai_embeddings=use_openai,
            use_local_llm=use_local_llm,
        )
        st.session_state.initialized = True
    except Exception as e:
        st.error(f"Initialization error: {str(e)}")
        st.session_state.initialized = False
        st.session_state.search_engine = None


def main() -> None:
    """Main application function."""
    
    st.title("🔍 Vectorized Document Search")
    st.markdown(
        "Intelligent tool combining document structuring, embeddings, "
        "vector semantic search and generative AI for fast and contextualized searches."
    )
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("Document Indexing")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "csv", "doc", "docx"],
            accept_multiple_files=True,
        )
        
        # Directory selection
        directory_path = st.text_input(
            "Path to document directory",
            placeholder="e.g.: ./documents",
        )
        
        if st.button("📚 Index Documents", type="primary"):
            if not st.session_state.initialized:
                st.error("Search engine not initialized")
                return
            
            try:
                with st.spinner("Indexing in progress..."):
                    file_paths = None
                    if uploaded_files:
                        # Save uploaded files
                        upload_dir = Path(config.UPLOAD_DIR)
                        upload_dir.mkdir(exist_ok=True)
                        file_paths = []
                        for uploaded_file in uploaded_files:
                            file_path = upload_dir / uploaded_file.name
                            with open(file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            file_paths.append(str(file_path))
                    
                    directory = directory_path if directory_path else None
                    
                    num_docs = st.session_state.search_engine.index_documents(
                        file_paths=file_paths,
                        directory=directory,
                    )
                    
                    st.success(f"✅ {num_docs} documents indexed successfully!")
                    st.rerun()
                    
            except Exception as e:
                st.error(f"Indexing error: {str(e)}")
        
        st.divider()
        
        # Statistics
        st.subheader("📊 Statistics")
        if st.session_state.initialized:
            try:
                stats = st.session_state.search_engine.get_stats()
                st.json(stats)
            except Exception as e:
                st.warning(f"Unable to load statistics: {str(e)}")
        
        st.divider()
        
        # Search parameters
        st.subheader("🔎 Search Parameters")
        top_k = st.slider(
            "Number of results (k)",
            min_value=1,
            max_value=20,
            value=config.TOP_K_RESULTS,
            help="Number of similar documents to return",
        )
        
        generate_answer = st.checkbox(
            "Generate LLM answer",
            value=True,
            help="Use LLM to generate a contextualized answer",
        )
    
    # Main search area
    st.header("Search")
    
    query = st.text_input(
        "Enter your question or search query",
        placeholder="E.g.: What is vector search?",
        key="search_query",
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Display results
    if search_button and query:
        if not st.session_state.initialized:
            st.error("Search engine not initialized")
            return
        
        try:
            with st.spinner("Searching..."):
                results = st.session_state.search_engine.search(
                    query=query,
                    k=top_k,
                    return_context=True,
                    generate_answer=generate_answer,
                )
            
            # Display LLM answer
            if results.get("answer"):
                st.subheader("💡 Generated Answer")
                st.markdown(results["answer"])
                
                # Display sources
                if results.get("sources"):
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(results["sources"], 1):
                            st.text(f"{i}. {source}")
            elif results.get("answer_error"):
                # Display informative error message
                error_msg = results.get("answer_error", "")
                st.warning("⚠️ LLM answer generation unavailable")
                with st.expander("ℹ️ Error Details"):
                    st.error(error_msg)
                    if "ollama" in error_msg.lower() or "10061" in error_msg:
                        st.info(
                            "💡 **Solution:** To use local LLM:\n"
                            "1. Install Ollama from https://ollama.ai\n"
                            "2. Start Ollama in a terminal: `ollama serve`\n"
                            "3. Download a model: `ollama pull llama3.2`\n\n"
                            "Or configure OpenAI in your `.env` file with `OPENAI_API_KEY`"
                        )
            
            # Display found documents
            st.subheader(f"📄 Found Documents ({results['num_results']})")
            
            if results.get("documents"):
                for i, doc_info in enumerate(results["documents"], 1):
                    with st.expander(
                        f"Document {i}: {doc_info['metadata'].get('filename', 'Unknown')}"
                    ):
                        st.markdown("**Content:**")
                        st.text_area(
                            "Document content",
                            value=doc_info["content"],
                            height=200,
                            key=f"doc_content_{i}",
                            label_visibility="collapsed",
                        )
                        st.markdown("**Metadata:**")
                        st.json(doc_info["metadata"])
            else:
                st.info("No documents found for this query.")
                
        except VectorSearchError as e:
            st.error(f"Search error: {str(e)}")
        except Exception as e:
            st.error(f"Unexpected error: {str(e)}")
            logger.exception("Error during search")
    
    # Help section
    with st.expander("ℹ️ Help"):
        st.markdown("""
        ### How to use this tool:
        
        1. **Indexing**: Upload documents or specify a directory in the sidebar
        2. **Search**: Enter a question or query in the search field
        3. **Results**: Review the generated answer and relevant documents
        
        ### Supported formats:
        - PDF (.pdf)
        - Text (.txt)
        - Markdown (.md)
        - CSV (.csv)
        - Word (.doc, .docx)
        
        ### Features:
        - Vector semantic search
        - Contextualized answer generation with LLM
        - Support for multiple document formats
        - Persistent indexing
        """)


if __name__ == "__main__":
    main()
