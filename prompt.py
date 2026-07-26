"""
Prompt Engineering module for the RAG Chatbot.

Defines strict system instructions, RAG prompt templates, fallback response constants,
and chat history formatting utilities to ensure responses are strictly grounded
in the provided document context without hallucination.
"""

from typing import Dict, List, Union
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Exact required fallback response string when context does not contain the answer
EXACT_FALLBACK_RESPONSE = "I couldn't find the answer in the uploaded documents."

# System instruction forcing strict context grounding
SYSTEM_INSTRUCTION = f"""You are an AI assistant that answers questions only from the provided document context.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the provided Document Context below.
2. Do NOT use outside knowledge, prior training knowledge, or assumptions.
3. Do NOT make up or infer information that is not explicitly stated in the context.
4. If the context does not contain sufficient information to answer the question accurately, you MUST respond with EXACTLY this string and nothing else:
"{EXACT_FALLBACK_RESPONSE}"
"""


def format_chat_history(messages: List[Dict[str, str]]) -> str:
    """
    Format session chat history list into a clean, human-readable text string for prompt context.

    Args:
        messages (List[Dict[str, str]]): List of message dictionaries, e.g.
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]

    Returns:
        str: Formatted chat history text string.
    """
    if not messages:
        return "No prior chat history."

    formatted_lines: List[str] = []
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if content:
            formatted_lines.append(f"{role}: {content}")

    return "\n".join(formatted_lines)


def get_rag_prompt_template() -> ChatPromptTemplate:
    """
    Construct the ChatPromptTemplate for Google Gemini RAG chain.

    Template components:
      1. System instruction with strict anti-hallucination guardrails.
      2. Formatted Document Context.
      3. Formatted Session Chat History.
      4. User Question.

    Returns:
        ChatPromptTemplate: LangChain prompt template.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTION),
            (
                "human",
                """---
DOCUMENT CONTEXT:
{context}

---
CONVERSATION HISTORY:
{chat_history}

---
USER QUESTION:
{question}

Provide a direct, accurate answer based ONLY on the Document Context above. If the context does not answer the question, respond with: "{EXACT_FALLBACK_RESPONSE}"
""",
            ),
        ]
    )
    return prompt
