
# 🎓 College Knowledge Assistant

A fully local Retrieval-Augmented Generation (RAG) application that allows students to upload college PDF documents and ask questions using AI.

The application retrieves relevant information from uploaded documents and generates answers with source citations.

## ✨ Features

- Upload multiple PDF documents.
- Extract and process PDF text.
- Split documents into overlapping chunks.
- Generate embeddings locally.
- Store and retrieve vectors using ChromaDB.
- Generate answers using a locally running Ollama model.
- Display source document names and page numbers.
- No cloud LLM or hosted vector database required.

## 🏗️ Architecture

PDF Documents → Text Extraction → Chunking → Embeddings → ChromaDB

Student Question → Embedding → Similarity Search → Retrieved Context → Ollama LLM → Answer with Sources

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| User Interface | Streamlit |
| Programming Language | Python |
| PDF Processing | PyMuPDF |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Local LLM Runtime | Ollama |
| Language Model | Qwen 3.5 4B |

## 📋 Prerequisites

Install the following before running the application:

1. Python 3.12
2. Ollama

Download Ollama:
https://ollama.com/download

## 🚀 Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd college-rag
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 5. Download the local language model

```powershell
ollama pull qwen3.5:4b
```

Ensure Ollama is running before launching the application.

### 6. Run the application

```powershell
streamlit run app.py
```

The application will open in your browser.

## 📚 How to Use

1. Upload one or more PDF documents.
2. Click **Process Documents**.
3. Wait for document processing and embedding generation.
4. Enter a question about the uploaded documents.
5. Click **Ask Assistant**.
6. Review the generated answer and source references.

## 🔒 Privacy and Local Execution

- Documents are processed locally.
- Embeddings are generated locally.
- ChromaDB runs on the local machine.
- Answers are generated using Ollama locally.
- No hosted LLM or cloud vector database is used.

The embedding model is downloaded automatically on first use.

## 📁 Project Structure

```text
college-rag/
├── rag/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── generator.py
├── data/
├── documents/
├── .streamlit/
│   └── config.toml
├── app.py
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🎯 Learning Objectives

This project demonstrates:

- Retrieval-Augmented Generation (RAG)
- Text embeddings and semantic search
- Vector databases
- Document ingestion and chunking
- Local Large Language Models
- Grounded AI responses with source citations

## 📄 License

MIT License
