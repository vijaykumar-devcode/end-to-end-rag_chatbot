"""
Vector Store module for the RAG Chatbot.

Manages text chunking via RecursiveCharacterTextSplitter, FAISS vector index creation,
local disk persistence, vector database loading, clearing, and retriever instantiation.
"""

import logging
import shutil
from pathlib import Path
from typing import List, Optional, Union

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import get_embedding_model
from utils import BASE_DIR

logger = logging.getLogger(__name__)

# Default vector store directory path
DEFAULT_VECTOR_STORE_DIR = BASE_DIR / "vector_store"


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split LangChain Document objects into smaller text chunks while preserving metadata.

    Args:
        documents (List[Document]): List of input documents.
        chunk_size (int): Max character count per chunk. Default 1000.
        chunk_overlap (int): Overlap character count between chunks. Default 200.

    Returns:
        List[Document]: List of chunked Document objects with preserved metadata.
    """
    if not documents:
        logger.warning("No documents provided for splitting.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    logger.info("Split %d document page(s) into %d text chunk(s).", len(documents), len(chunks))
    return chunks


def vector_store_exists(store_dir: Union[str, Path] = DEFAULT_VECTOR_STORE_DIR) -> bool:
    """
    Check if a valid FAISS index file structure exists in the specified directory.

    Args:
        store_dir (Union[str, Path]): Target vector store directory.

    Returns:
        bool: True if index files exist, False otherwise.
    """
    target_path = Path(store_dir)
    faiss_index = target_path / "index.faiss"
    faiss_pkl = target_path / "index.pkl"
    return faiss_index.exists() and faiss_pkl.exists()


def save_vector_store(
    vector_store: FAISS,
    store_dir: Union[str, Path] = DEFAULT_VECTOR_STORE_DIR,
) -> None:
    """
    Persist FAISS vector database index locally to disk.

    Args:
        vector_store (FAISS): Target FAISS vector store object.
        store_dir (Union[str, Path]): Directory to save FAISS index files.
    """
    target_path = Path(store_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_path))
    logger.info("Saved FAISS vector store to '%s'.", target_path)


def create_vector_store(
    documents: List[Document],
    store_dir: Union[str, Path] = DEFAULT_VECTOR_STORE_DIR,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> FAISS:
    """
    Chunk documents, generate local HuggingFace embeddings, create a FAISS index,
    and save the index to disk.

    Args:
        documents (List[Document]): Processed input documents.
        store_dir (Union[str, Path]): Directory path to store the FAISS index.
        chunk_size (int): Chunk size for text splitter.
        chunk_overlap (int): Chunk overlap for text splitter.

    Returns:
        FAISS: Created and saved FAISS vector store instance.

    Raises:
        ValueError: If documents list is empty or invalid.
        RuntimeError: If embedding model fails or FAISS creation fails.
    """
    if not documents:
        raise ValueError("Cannot create vector store: Provided document list is empty.")

    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("Failed to create text chunks from documents.")

    logger.info("Generating embeddings and building FAISS vector database...")
    embeddings = get_embedding_model()

    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        save_vector_store(vector_store, store_dir=store_dir)
        return vector_store
    except Exception as err:
        logger.error("Failed to create FAISS vector store: %s", str(err))
        raise RuntimeError(f"Error creating FAISS vector store: {err}") from err


def load_vector_store(
    store_dir: Union[str, Path] = DEFAULT_VECTOR_STORE_DIR,
) -> Optional[FAISS]:
    """
    Load an existing FAISS vector database index from disk.

    Args:
        store_dir (Union[str, Path]): Directory containing saved FAISS index.

    Returns:
        Optional[FAISS]: Loaded FAISS vector store, or None if index does not exist.

    Raises:
        RuntimeError: If vector store loading fails or is corrupted.
    """
    target_path = Path(store_dir)

    if not vector_store_exists(target_path):
        logger.info("No existing FAISS index found at '%s'.", target_path)
        return None

    logger.info("Loading existing FAISS index from '%s'...", target_path)
    embeddings = get_embedding_model()

    try:
        vector_store = FAISS.load_local(
            folder_path=str(target_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("Successfully loaded FAISS vector store.")
        return vector_store
    except Exception as err:
        logger.error("Failed to load FAISS index from '%s': %s", target_path, str(err))
        raise RuntimeError(f"Corrupted or incompatible FAISS index at '{target_path}': {err}") from err


def clear_vector_store(store_dir: Union[str, Path] = DEFAULT_VECTOR_STORE_DIR) -> bool:
    """
    Delete local FAISS vector store files from disk.

    Args:
        store_dir (Union[str, Path]): Path to vector store directory.

    Returns:
        bool: True if cleared successfully, False otherwise.
    """
    target_path = Path(store_dir)
    try:
        if target_path.exists():
            shutil.rmtree(target_path)
            target_path.mkdir(parents=True, exist_ok=True)
            logger.info("Cleared FAISS vector store at '%s'.", target_path)
        return True
    except Exception as err:
        logger.error("Failed to clear vector store directory '%s': %s", target_path, str(err))
        return False


def get_retriever(
    vector_store: FAISS,
    k: int = 4,
    search_type: str = "similarity",
) -> VectorStoreRetriever:
    """
    Get a LangChain retriever interface for similarity search.

    Args:
        vector_store (FAISS): Target FAISS vector store.
        k (int): Top K relevant chunks to retrieve (default: 4).
        search_type (str): Retrieval strategy ('similarity', 'mmr', etc.).

    Returns:
        VectorStoreRetriever: Configured vector store retriever.
    """
    if vector_store is None:
        raise ValueError("Cannot create retriever: Vector store is None.")

    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )
