# 🤖 End-to-End Production-Ready RAG Chatbot

An enterprise-grade, Production-Ready Retrieval-Augmented Generation (RAG) Chatbot application built using **Python 3.11**, **LangChain**, **Google Gemini API**, **FAISS Vector Database**, **HuggingFace Local Embeddings**, and **Streamlit**.

This chatbot allows users to upload PDF documents and ask questions based strictly on the uploaded knowledge base, delivering accurate answers grounded in document context with page-level citations while completely eliminating hallucination.

---

## 🌟 Key Features

- 📄 **Multiple PDF Support**: Upload and process single or batch PDF documents simultaneously.
- ⚡ **Local HuggingFace Embeddings**: Generates document embeddings locally using `sentence-transformers/all-MiniLM-L6-v2` without external embedding API costs.
- 🔍 **FAISS Vector Database**: Efficient local vector index creation, persistence, and dynamic load/reload.
- 🎯 **Semantic Similarity Search**: High-accuracy retrieval of top relevant context chunks ($k=4$).
- 🤖 **Google Gemini Integration**: Uses Google Gemini (`gemini-3.5-flash`) for factual context-driven question answering via LangChain Expression Language (LCEL).
- 🛡️ **Zero-Hallucination Guardrails**: Strictly restricted to document context. Responds with `"I couldn't find the answer in the uploaded documents."` if the answer is missing.
- 📚 **Source Attribution & Citations**: Displays source document names, 1-indexed page numbers, and exact chunk snippets for complete auditability.
- 💬 **Conversational Memory**: Session-based multi-turn chat history allowing follow-up questions.
- 🎨 **Modern Streamlit Interface**: Professional dark-themed UI featuring glassmorphism elements, sidebar monitors, progress bars, and custom CSS callouts.

---

## 🛠️ Tech Stack

- **Language**: Python 3.11
- **Orchestration**: LangChain (`langchain`, `langchain-community`, `langchain-core`, `langchain-google-genai`, `langchain-huggingface`)
- **LLM**: Google Gemini API (`gemini-3.5-flash`)
- **Embeddings**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (Local, GPU/CPU auto-detection)
- **Vector Storage**: FAISS (`faiss-cpu`)
- **UI Framework**: Streamlit
- **PDF Extraction**: PyPDF / PyPDFLoader
- **Configuration**: Python-dotenv

---

## 📐 RAG Pipeline Architecture

```mermaid
graph TD
    A[PDF Upload] --> B[PDF Text Extraction]
    B --> C[Document Chunking]
    C --> D[HuggingFace Embeddings]
    D --> E[FAISS Vector Store]
    
    F[User Question] --> G[FAISS Similarity Search]
    E --> G
    G --> H[Retrieve Context Chunks]
    H --> I[Prompt Assembly]
    F --> I
    I --> J[Google Gemini LLM]
    J --> K[Final Answer + Source Citations]
```

### 🧩 Component Relationship Diagram

```text
+-----------------------------------------------------------------------------------+
|                            STREAMLIT FRONTEND (app.py)                            |
+------------------------------------------+----------------------------------------+
                                           |
                   +-----------------------+-----------------------+
                   |                                               |
                   v                                               v
     [Document Ingestion Flow]                           [User Question Flow]
                   |                                               |
                   v                                               v
     +---------------------------+                   +---------------------------+
     |  pdf_loader.py            |                   |  chatbot.py               |
     |  - PyPDFLoader / PyPDF    |                   |  - Conversational Chain   |
     +-------------+-------------+                   +-------------+-------------+
                   |                                               |
                   v                                               v
     +---------------------------+                   +---------------------------+
     |  vector_store.py          |                   |  vector_store.py          |
     |  - Text Splitter          |                   |  - Similarity Search      |
     |  - Recursive Split        |                   |  - Top k=4 Chunks         |
     +-------------+-------------+                   +-------------+-------------+
                   |                                               |
                   v                                               v
     +---------------------------+                   +---------------------------+
     |  embeddings.py            |                   |  prompt.py                |
     |  - HuggingFace Embeddings |                   |  - System Guardrails      |
     |  - Local Execution        |                   |  - Context Injection      |
     +-------------+-------------+                   +-------------+-------------+
                   |                                               |
                   v                                               v
     +---------------------------+                   +---------------------------+
     |  FAISS Vector Database    |==================>|  Google Gemini API        |
     |  (vector_store/ index)    | (Context Chunks)  |  (gemini-3.5-flash)       |
     +---------------------------+                   +-------------+-------------+
                                                                   |
                                                                   v
                                                     +---------------------------+
                                                     |  Grounded Answer          |
                                                     |  + Source Citations       |
                                                     +---------------------------+
```

---

## 📂 Project Structure

```text
RAG_Chatbot/
├── app.py              # Streamlit UI, session management, sidebar controls, & chat interface
├── chatbot.py          # Google Gemini LLM init, LCEL RAG chain, & question-answering logic
├── vector_store.py     # Document chunking, FAISS index creation, persistence, & retrieval
├── pdf_loader.py       # Multi-PDF document loading, metadata assignment, & PDF validation
├── embeddings.py       # Local HuggingFace sentence-transformer embeddings loader (GPU/CPU)
├── prompt.py           # Strict RAG system instructions, prompt templates, & history formatters
├── utils.py            # Environment loading, file saving, PDF validation, & error formatting
├── requirements.txt    # Python package dependencies
├── .env.example        # Environment variable configuration template
├── .gitignore          # Git ignore rules for API keys, cache, virtualenvs, and data
├── README.md           # Project documentation
│
├── uploaded_files/     # Directory storing uploaded PDF documents
├── vector_store/       # Directory storing local FAISS index files (index.faiss, index.pkl)
└── data/               # Project data directory
```

---

## 🚀 Quick Start Guide

### 1. Clone Repository & Navigate to Directory
```bash
git clone https://github.com/your-username/RAG_Chatbot.git
cd RAG_Chatbot
```

### 2. Create Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` and add your Google Gemini API key:
```env
GOOGLE_API_KEY=your_actual_google_api_key_here
GEMINI_MODEL=gemini-3.5-flash
```
> 💡 Obtain a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Launch Streamlit App
```bash
streamlit run app.py
```

---

## 📖 How It Works

1. **Document Upload**: Users upload PDF files via the Streamlit sidebar.
2. **Text Processing & Chunking**: `pdf_loader.py` validates and reads the PDFs with metadata (document name, page number). `vector_store.py` splits text into chunks of 1000 characters with 200 character overlap.
3. **Local Embedding & FAISS Indexing**: `embeddings.py` loads `sentence-transformers/all-MiniLM-L6-v2` locally and indexes chunks inside a local FAISS vector store saved under `vector_store/`.
4. **Context Retrieval**: When a question is submitted, `vector_store.py` retrieves the top 4 most relevant text chunks via cosine similarity.
5. **Grounded Generation**: `chatbot.py` passes the retrieved context, chat history, and question to Google Gemini (`gemini-3.5-flash`).
6. **Citation Display**: The final response includes expanders detailing exact source PDF names, page numbers, and retrieved snippets.

---

## 🛡️ Anti-Hallucination Guardrails

The chatbot is enforced with strict system instructions:
- It answers **only** using information present in the retrieved document context.
- It never uses external training knowledge.
- If the context does not contain the answer, it returns **exactly**:
  > `"I couldn't find the answer in the uploaded documents."`

---

## 💡 Example Queries

- *"What is the main summary of the uploaded document?"*
- *"What are the core technical requirements listed on page 3?"*
- *"Find information regarding project delivery deadlines."*
- *"What conclusions or recommendations are provided?"*

---

## 🔮 Future Improvements

- [ ] Support additional file formats (`.docx`, `.txt`, `.csv`).
- [ ] Add Hybrid Search (BM25 + Dense FAISS Retrieval).
- [ ] Integrate user authentication and multi-tenant vector storage.
- [ ] Add automated RAG evaluation metrics using Ragas / Trulens.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
