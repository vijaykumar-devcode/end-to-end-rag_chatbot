"""
Streamlit Web Application for the RAG Chatbot.

Provides a modern, high-aesthetic dark interface for uploading PDFs,
building/managing FAISS vector database indices, chatting with Google Gemini,
and inspecting retrieved document chunks with page attribution.
"""
from typing import Union
from pathlib import Path
from typing import Any, Dict, List, Optional
import streamlit as st

from chatbot import ask_question, get_llm
from pdf_loader import load_multiple_pdfs
from utils import (
    BASE_DIR,
    ensure_directories,
    format_error_message,
    format_success_message,
    load_environment,
    save_uploaded_file,
    validate_pdf_file,
)
from vector_store import (
    clear_vector_store,
    create_vector_store,
    load_vector_store,
    vector_store_exists,
)

# Target directories
UPLOAD_DIR = BASE_DIR / "uploaded_files"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


def inject_custom_css() -> None:
    """Inject custom CSS styling for high visual appeal and dark theme elements."""
    st.markdown(
        """
        <style>
        /* Modern Gradient Title */
        .main-header {
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #6EE7B7 0%, #3B82F6 50%, #9333EA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }

        .sub-header {
            font-size: 1.1rem;
            color: #9CA3AF;
            margin-bottom: 1.5rem;
        }

        /* Status Badge Styling */
        .status-badge-ok {
            background-color: #065F46;
            color: #34D399;
            padding: 0.3rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
        }

        .status-badge-warn {
            background-color: #78350F;
            color: #FBBF24;
            padding: 0.3rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
        }

        /* Source Card Container */
        .source-card {
            border-left: 4px solid #3B82F6;
            background-color: #1F2937;
            padding: 0.75rem 1rem;
            border-radius: 0.375rem;
            margin-bottom: 0.75rem;
        }

        .source-meta {
            font-weight: 700;
            color: #60A5FA;
            font-size: 0.9rem;
            margin-bottom: 0.4rem;
        }

        .source-snippet {
            font-size: 0.875rem;
            color: #D1D5DB;
            font-style: italic;
            background-color: #111827;
            padding: 0.5rem;
            border-radius: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables for chat history and vector store."""
    ensure_directories()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    if "vector_store" not in st.session_state:
        # Attempt loading an existing vector store from disk on startup
        if vector_store_exists(VECTOR_STORE_DIR):
            try:
                st.session_state.vector_store = load_vector_store(VECTOR_STORE_DIR)
            except Exception:
                st.session_state.vector_store = None
        else:
            st.session_state.vector_store = None


def render_sidebar() -> None:
    """Render sidebar controls, document upload, status monitors, and reset options."""
    st.sidebar.image("https://img.icons8.com/color/96/000000/pdf-2.png", width=64)
    st.sidebar.title("📚 Knowledge Base")

    env_vars = load_environment()
    api_key = env_vars.get("GOOGLE_API_KEY", "")
    model_name = env_vars.get("GEMINI_MODEL", "gemini-3.5-flash")

    # 1. API Status Monitor
    st.sidebar.markdown("### 🔑 API Configuration")
    if api_key:
        st.sidebar.markdown(
            f'<div class="status-badge-ok">✅ Gemini Connected ({model_name})</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div class="status-badge-warn">⚠️ API Key Missing (.env)</div>',
            unsafe_allow_html=True,
        )

    st.sidebar.divider()

    # 2. PDF Document Uploader
    st.sidebar.markdown("### 📄 Document Upload")
    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files to add to the RAG knowledge base.",
    )

    if uploaded_files:
        st.sidebar.caption(f"Selected {len(uploaded_files)} file(s):")
        for f in uploaded_files:
            st.sidebar.text(f"• {f.name} ({f.size / 1024:.1f} KB)")

    # 3. Process Documents Action
    process_btn = st.sidebar.button(
        "⚡ Process Documents",
        use_container_width=True,
        type="primary",
        disabled=not uploaded_files,
    )

    if process_btn and uploaded_files:
        handle_document_processing(uploaded_files)

    st.sidebar.divider()

    # 4. Vector Store Status Indicator
    st.sidebar.markdown("### 📊 Vector Database")
    if st.session_state.vector_store is not None:
        st.sidebar.markdown(
            '<div class="status-badge-ok">🟢 FAISS Index Ready</div>',
            unsafe_allow_html=True,
        )
        if st.session_state.processed_files:
            st.sidebar.markdown("**Indexed Documents:**")
            for fname in st.session_state.processed_files:
                st.sidebar.caption(f"- {fname}")
    else:
        st.sidebar.markdown(
            '<div class="status-badge-warn">🔴 No Vector Index Loaded</div>',
            unsafe_allow_html=True,
        )

    st.sidebar.divider()

    # 5. Management Controls
    st.sidebar.markdown("### ⚙️ Session Controls")
    col_clear, col_reset = st.sidebar.columns(2)

    with col_clear:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col_reset:
        if st.button("🗑️ Reset DB", use_container_width=True):
            clear_vector_store(VECTOR_STORE_DIR)
            st.session_state.vector_store = None
            st.session_state.processed_files = []
            st.session_state.messages = []
            st.sidebar.success("Vector database reset successfully.")
            st.rerun()


def handle_document_processing(uploaded_files: List[Any]) -> None:
    """
    Workflow for processing uploaded PDF files into FAISS vector database.

    Args:
        uploaded_files (List[Any]): List of Streamlit UploadedFile objects.
    """
    progress_bar = st.sidebar.progress(0)
    status_text = st.sidebar.empty()

    saved_paths: List[Path] = []
    processed_names: List[str] = []

    try:
        # Step A: Save uploaded files locally & validate
        status_text.text("1/4 Saving uploaded files...")
        progress_bar.progress(25)

        for file_obj in uploaded_files:
            content_bytes = file_obj.getvalue()
            is_valid, msg = validate_pdf_file(content_bytes)

            if not is_valid:
                st.sidebar.error(f"Validation error for '{file_obj.name}': {msg}")
                continue

            saved_path = save_uploaded_file(content_bytes, file_obj.name, UPLOAD_DIR)
            saved_paths.append(saved_path)
            processed_names.append(file_obj.name)

        if not saved_paths:
            st.sidebar.error("No valid PDF files were uploaded or saved.")
            progress_bar.empty()
            status_text.empty()
            return

        # Step B: Load PDF pages into LangChain Documents
        status_text.text("2/4 Extracting document text...")
        progress_bar.progress(50)
        documents = load_multiple_pdfs(saved_paths)

        if not documents:
            st.sidebar.error("Failed to extract text from the uploaded PDF documents.")
            progress_bar.empty()
            status_text.empty()
            return

        # Step C: Chunk text & Build FAISS Vector Database
        status_text.text("3/4 Generating embeddings & FAISS index...")
        progress_bar.progress(75)

        vector_store = create_vector_store(
            documents=documents,
            store_dir=VECTOR_STORE_DIR,
            chunk_size=1000,
            chunk_overlap=200,
        )

        # Step D: Update Session State
        status_text.text("4/4 Finalizing setup...")
        progress_bar.progress(100)

        st.session_state.vector_store = vector_store
        st.session_state.processed_files = processed_names

        st.sidebar.success(
            f"Successfully processed {len(processed_names)} document(s) with {len(documents)} total page(s)!"
        )

    except Exception as err:
        st.sidebar.error(format_error_message(err))
    finally:
        progress_bar.empty()
        status_text.empty()


def render_sources_expander(sources: List[Dict[str, Union[str, int]]]) -> None:
    """
    Render expandable UI section displaying source PDF file name, page number, and chunk snippet.

    Args:
        sources (List[Dict[str, Union[str, int]]]): List of source metadata dictionaries.
    """
    if not sources:
        return

    with st.expander("📚 View Source Documents & Retrieved Context"):
        for idx, src in enumerate(sources, start=1):
            doc_name = src.get("source", "Unknown Document")
            page_num = src.get("page", 1)
            snippet = src.get("content", "")

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">📄 Source {idx}: {doc_name} (Page {page_num})</div>
                    <div class="source-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_main_chat() -> None:
    """Render main application header, chat history stream, and input box."""
    st.markdown('<div class="main-header">🤖 AI Document RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Ask questions grounded strictly in your uploaded PDF knowledge base powered by Google Gemini & FAISS</div>',
        unsafe_allow_html=True,
    )

    # 1. Initial Welcome Banner if no messages exist
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hello! 👋 I am your RAG Chatbot assistant. Upload your PDF documents in the sidebar "
                "and click **Process Documents** to start asking questions."
            )

    # 2. Render Existing Chat Messages
    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]
        sources = message.get("sources", [])

        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant" and sources:
                render_sources_expander(sources)

    # 3. Chat Input Box
    user_query = st.chat_input("Ask a question based on your uploaded documents...")

    if user_query:
        # Append User Query
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            if st.session_state.vector_store is None:
                warning_msg = (
                    "⚠️ No document knowledge base found. Please upload PDF documents "
                    "in the sidebar and click **Process Documents** first."
                )
                st.warning(warning_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": warning_msg, "sources": []}
                )
            else:
                with st.spinner("🔍 Searching document context and generating answer via Gemini..."):
                    # Format session history for conversational context
                    history_for_rag = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ]

                    response_data = ask_question(
                        question=user_query,
                        vector_store=st.session_state.vector_store,
                        chat_history=history_for_rag,
                        k=4,
                    )

                    answer_text = response_data.get("answer", "")
                    sources = response_data.get("sources", [])

                    st.markdown(answer_text)
                    if sources:
                        render_sources_expander(sources)

                    # Save to Session State
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": sources,
                        }
                    )


def main() -> None:
    """Main application entry point."""
    st.set_page_config(
        page_title="RAG Chatbot | AI Document QA",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    initialize_session_state()
    render_sidebar()
    render_main_chat()


if __name__ == "__main__":
    main()
