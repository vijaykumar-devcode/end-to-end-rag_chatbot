"""
Embeddings module for the RAG Chatbot.

Manages initialization and caching of HuggingFace local embedding models
(defaulting to 'sentence-transformers/all-MiniLM-L6-v2') with automatic
CPU/CUDA device selection.
"""

import functools
import logging

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

import torch

logger = logging.getLogger(__name__)

# Default sentence transformer embedding model
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def detect_device() -> str:
    """
    Detect the optimal execution hardware device (CUDA or CPU).

    Returns:
        str: 'cuda' if NVIDIA GPU with CUDA is available, otherwise 'cpu'.
    """
    if torch.cuda.is_available():
        logger.info("CUDA GPU detected. Using GPU for embedding acceleration.")
        return "cuda"
    logger.info("No CUDA GPU detected. Using CPU for embeddings.")
    return "cpu"


@functools.lru_cache(maxsize=1)
def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Initialize and return a cached HuggingFaceEmbeddings instance.

    Uses an LRU cache singleton pattern to avoid reloading the model weights
    repeatedly into memory during application lifecycle.

    Args:
        model_name (str): Name or path of the HuggingFace sentence-transformer model.

    Returns:
        HuggingFaceEmbeddings: Initialized local embedding model instance.

    Raises:
        RuntimeError: If embedding model initialization or weight loading fails.
    """
    device = detect_device()
    logger.info("Initializing HuggingFace embedding model: '%s' on device: '%s'", model_name, device)

    try:
        model_kwargs = {"device": device}
        encode_kwargs = {"normalize_embeddings": True}

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )

        logger.info("HuggingFace embedding model '%s' loaded successfully.", model_name)
        return embeddings

    except ImportError as imp_err:
        logger.error("Required embedding package missing: %s", str(imp_err))
        raise RuntimeError(
            "Missing required embedding dependencies. Ensure 'sentence-transformers' and "
            "'langchain-huggingface' are installed."
        ) from imp_err
    except Exception as err:
        logger.error("Failed to load embedding model '%s': %s", model_name, str(err))
        raise RuntimeError(f"Error loading HuggingFace embedding model '{model_name}': {err}") from err
