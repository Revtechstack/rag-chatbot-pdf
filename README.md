# RAG Chatbot: Chat with Your PDF Documents

A Retrieval-Augmented Generation (RAG) application built with Python, LangChain, FAISS and Google Gemini. Upload a PDF document, ask questions and receive context-based answers generated using information retrieved from the document.

**Author:** Revathi Krishnasamy

## Project Overview

This project demonstrates an end-to-end RAG workflow that enables users to interact with PDF documents through a conversational interface.

The application extracts PDF content, splits the text into smaller chunks, generates embeddings, stores them in a FAISS vector index and retrieves relevant information to provide context-grounded answers using Google Gemini.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Frontend | Streamlit 1.52.2 |
| PDF Processing | pdfplumber 0.11.8 |
| LLM Framework | LangChain 1.2.0 |
| Embedding Model | Google Gemini `gemini-embedding-001` |
| Language Model | Google Gemini `gemini-3.5-flash-lite` |
| Vector Store | FAISS (CPU) |
| Text Splitting | RecursiveCharacterTextSplitter |
| Retrieval | Maximal Marginal Relevance (MMR) |
| Prompt Management | LangChain ChatPromptTemplate |

## RAG Architecture

The application follows two main processing flows.

**Document indexing**

PDF Upload → Text Extraction → Text Chunking → Embedding Generation → FAISS Vector Index

**Question answering**

User Question → MMR Similarity Retrieval → Relevant Context → Prompt Construction → Gemini LLM → Generated Answer

## Technical Implementation

### 1. PDF Text Extraction
Uses `pdfplumber` to extract text from uploaded PDF documents, processing the document page by page.

### 2. Text Chunking
Uses LangChain's `RecursiveCharacterTextSplitter` to divide extracted text into manageable chunks.

- Chunk size: 1,000 characters
- Chunk overlap: 200 characters

Overlapping chunks help preserve context across chunk boundaries.

### 3. Embedding Generation
Uses Google's `gemini-embedding-001` embedding model through `GoogleGenerativeAIEmbeddings` to convert text chunks into vector representations.

### 4. Vector Indexing
Uses FAISS to create an in-memory vector index through LangChain's FAISS integration.

The index supports efficient similarity-based retrieval of relevant document content.

### 5. Information Retrieval
Uses Maximal Marginal Relevance (MMR) retrieval to balance relevance and diversity in the selected document chunks.

- `k = 8`: Number of chunks returned to the language model.
- `fetch_k = 20`: Number of candidate chunks considered during retrieval.

### 6. LLM Integration and Answer Generation
Uses Google's `gemini-3.5-flash-lite` model through `ChatGoogleGenerativeAI`.

LangChain's prompt templates and runnable components connect retrieval, context formatting and answer generation into a processing chain.

The prompt instructs the model to:
- Answer using the retrieved document context.
- Include relevant details and explanations.
- Avoid relying on outside knowledge.
- Acknowledge when the requested information is unavailable in the retrieved context.

### 7. Streamlit Resource Caching
Uses `@st.cache_resource` to cache the vector store based on the uploaded PDF content.

This avoids repeating PDF extraction, chunking and embedding generation on every application rerun while the cached resource remains available.

## Key Features

- PDF document upload.
- Automated PDF text extraction and chunking.
- Google Gemini embedding integration.
- FAISS vector indexing and retrieval.
- MMR-based retrieval strategy.
- Context-grounded question answering.
- Suggested questions for common document queries.
- Streamlit interactive interface.
- Environment-based API key configuration.

## Setup and Execution

**Prerequisites:** Python 3.13, a Google Gemini API key and Git.

### 1. Clone the repository

```bash
git clone https://github.com/Revtechstack/rag-chatbot-pdf.git
cd rag-chatbot-pdf
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit your `.env` file to GitHub.

### 5. Run the application

```bash
python -m streamlit run ragchatbot.py
```

Open the local Streamlit URL displayed in the terminal.

## Current Implementation and Limitations

- The application processes text-based PDF documents. Image-only scanned PDFs require OCR, which is not currently implemented.
- The FAISS index is maintained in memory and cached using Streamlit. It is not currently persisted to disk.
- The application currently supports uploading one PDF at a time.
- API availability and usage are subject to Google Gemini model limits and quotas.

## Future Enhancements

- Persistent FAISS index storage and reloading.
- OCR support for scanned PDF documents.
- Multiple document ingestion.
- Improved conversation history and session management.
- Retrieval evaluation and optimisation.
- Enhanced error handling and document validation.

## Project Learning

This project provided practical experience in building a RAG application and integrating document processing, embeddings, vector search and generative AI.

It is an ongoing learning project, with further improvements planned as I explore more RAG techniques and AI application development.

**Repository:** https://github.com/Revtechstack/rag-chatbot-pdf