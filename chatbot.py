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


def parse_response_content(content: Any) -> str:
    """
    Extract clean string text from LLM response content, handling strings, lists of dicts,
    or lists of content blocks returned by langchain-google-genai.

    Args:
        content (Any): response.content object from ChatGoogleGenerativeAI.

    Returns:
        str: Cleaned text answer string.
    """
    if not content:
        return EXACT_FALLBACK_RESPONSE

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        extracted_text_parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                extracted_text_parts.append(block)
            elif isinstance(block, dict):
                if "text" in block and isinstance(block["text"], str):
                    extracted_text_parts.append(block["text"])
                elif "content" in block and isinstance(block["content"], str):
                    extracted_text_parts.append(block["content"])
            elif hasattr(block, "text") and isinstance(getattr(block, "text"), str):
                extracted_text_parts.append(getattr(block, "text"))

        if extracted_text_parts:
            return "\n".join(extracted_text_parts).strip()

    return str(content).strip()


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

        raw_content = response.content if response else None
        answer_text = parse_response_content(raw_content)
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
        err_msg = str(err)
        logger.error("Unexpected error in RAG pipeline: %s", err_msg, exc_info=True)

        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "Quota exceeded" in err_msg:
            friendly_quota_error = (
                "⚠️ **Google Gemini API Quota Exceeded (429 Rate Limit)**\n\n"
                "You have reached the free tier daily request limit for the selected Gemini model.\n\n"
                "**Solutions:**\n"
                "1. **Wait 20-30 seconds** and try asking your question again.\n"
                "2. **Switch to a higher quota model**: Set `GEMINI_MODEL=gemini-1.5-flash` in your `.env` file "
                "(which offers up to 1,500 free requests per day vs 20 for gemini-3.5-flash).\n"
                "3. Check your API usage at [Google AI Studio](https://aistudio.google.com/)."
            )
            return {
                "answer": friendly_quota_error,
                "sources": [],
                "retrieved_docs": [],
            }

        return {
            "answer": f"An error occurred while generating the answer: {err_msg}",
            "sources": [],
            "retrieved_docs": [],
        }
