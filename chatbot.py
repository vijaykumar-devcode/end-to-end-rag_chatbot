"""
Chatbot module for the RAG Chatbot.

Initializes the Google Gemini LLM (ChatGoogleGenerativeAI), constructs modern
LangChain Expression Language (LCEL) RAG chains, executes document retrieval,
and generates grounded answers with exact source attribution.
"""

import logging
from typing import Any, Dict, List, Optional, Union

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from prompt import EXACT_FALLBACK_RESPONSE, format_chat_history, get_rag_prompt_template
from utils import load_environment
from vector_store import get_retriever

logger = logging.getLogger(__name__)


def get_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """
    Initialize and return the Google Gemini LLM instance.

    Args:
        model_name (Optional[str]): Target Gemini model. Defaults to GEMINI_MODEL env var or 'gemini-3.5-flash'.
        temperature (float): Temperature for text generation (default 0.0 for deterministic factual QA).

    Returns:
        ChatGoogleGenerativeAI: Initialized Gemini model instance.

    Raises:
        ValueError: If GOOGLE_API_KEY is missing.
        RuntimeError: If Gemini client initialization fails.
    """
    env_vars = load_environment()
    api_key = env_vars.get("GOOGLE_API_KEY", "").strip()
    selected_model = model_name or env_vars.get("GEMINI_MODEL", "gemini-3.5-flash")

    if not api_key:
        raise ValueError(
            "Google API key is missing. Please set 'GOOGLE_API_KEY' in your .env file "
            "or environment variables."
        )

    try:
        logger.info("Initializing ChatGoogleGenerativeAI with model '%s'...", selected_model)
        llm = ChatGoogleGenerativeAI(
            model=selected_model,
            google_api_key=api_key,
            temperature=temperature,
            convert_system_message_to_human=False,
        )
        return llm
    except Exception as err:
        logger.error("Failed to initialize Google Gemini LLM: %s", str(err))
        raise RuntimeError(f"Could not connect to Google Gemini API: {err}") from err


def format_retrieved_docs(docs: List[Document]) -> str:
    """
    Format a list of retrieved LangChain Document objects into a single context string.

    Args:
        docs (List[Document]): List of retrieved document chunks.

    Returns:
        str: Formatted context string with document metadata boundaries.
    """
    if not docs:
        return ""

    context_parts: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown Document")
        page = doc.metadata.get("page", "N/A")
        content = doc.page_content.strip()
        context_parts.append(
            f"[Chunk {idx} | Document: {source} | Page: {page}]\n{content}"
        )

    return "\n\n".join(context_parts)


def extract_sources(docs: List[Document]) -> List[Dict[str, Union[str, int]]]:
    """
    Extract structured source information (filename, page number, chunk text) from documents.

    Args:
        docs (List[Document]): Retrieved document chunks.

    Returns:
        List[Dict[str, Union[str, int]]]: Structured list of source dictionaries.
    """
    sources: List[Dict[str, Union[str, int]]] = []
    for doc in docs:
        sources.append(
            {
                "source": str(doc.metadata.get("source", "Unknown")),
                "page": int(doc.metadata.get("page", 1)),
                "content": doc.page_content.strip(),
            }
        )
    return sources


def ask_question(
    question: str,
    vector_store: Optional[FAISS],
    chat_history: Optional[List[Dict[str, str]]] = None,
    k: int = 4,
) -> Dict[str, Any]:
    """
    Main RAG chatbot execution pipeline.

    Flow:
      1. Validates inputs and vector store availability.
      2. Retrieves top-k relevant document chunks via FAISS.
      3. Formats document context and multi-turn chat history.
      4. Invokes Google Gemini via LCEL chain.
      5. Returns structured answer, source metadata, and document snippets.

    Args:
        question (str): User query string.
        vector_store (Optional[FAISS]): Loaded FAISS vector store instance.
        chat_history (Optional[List[Dict[str, str]]]): List of prior message dicts.
        k (int): Number of top relevant document chunks to retrieve (default: 4).

    Returns:
        Dict[str, Any]: Dictionary containing:
            - 'answer': Generated answer string.
            - 'sources': List of source metadata dicts (filename, page, snippet).
            - 'retrieved_docs': Raw retrieved Document objects.
    """
    clean_question = question.strip()
    if not clean_question:
        return {
            "answer": "Please provide a valid non-empty question.",
            "sources": [],
            "retrieved_docs": [],
        }

    if vector_store is None:
        logger.warning("ask_question called with None vector store.")
        return {
            "answer": EXACT_FALLBACK_RESPONSE,
            "sources": [],
            "retrieved_docs": [],
        }

    history_list = chat_history if chat_history is not None else []

    try:
        # Step 1: Document Retrieval
        retriever = get_retriever(vector_store, k=k)
        retrieved_docs: List[Document] = retriever.invoke(clean_question)

        if not retrieved_docs:
            logger.info("Retriever returned 0 documents for query: '%s'", clean_question)
            return {
                "answer": EXACT_FALLBACK_RESPONSE,
                "sources": [],
                "retrieved_docs": [],
            }

        # Step 2: Format Context & Chat History
        context_str = format_retrieved_docs(retrieved_docs)
        history_str = format_chat_history(history_list)

        # Step 3: Initialize LLM and Prompt Chain
        llm = get_llm(temperature=0.0)
        prompt_template = get_rag_prompt_template()

        # Build LCEL chain: prompt -> llm
        chain = prompt_template | llm

        # Step 4: Generate Answer
        logger.info("Sending query and context to Google Gemini...")
        response = chain.invoke(
            {
                "context": context_str,
                "chat_history": history_str,
                "question": clean_question,
            }
        )

        answer_text = str(response.content).strip() if response and response.content else EXACT_FALLBACK_RESPONSE
        sources = extract_sources(retrieved_docs)

        return {
            "answer": answer_text,
            "sources": sources,
            "retrieved_docs": retrieved_docs,
        }

    except ValueError as val_err:
        logger.error("Validation error in chatbot: %s", str(val_err))
        return {
            "answer": f"Configuration Error: {val_err}",
            "sources": [],
            "retrieved_docs": [],
        }
    except Exception as err:
        logger.error("Unexpected error in RAG pipeline: %s", str(err), exc_info=True)
        return {
            "answer": f"An error occurred while generating the answer: {err}",
            "sources": [],
            "retrieved_docs": [],
        }
