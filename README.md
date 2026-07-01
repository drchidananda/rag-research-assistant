# RAG Research Assistant

Retrieval-Augmented Generation system for querying and citing a personal corpus of peer-reviewed research papers, built with Python, LangChain, FastAPI, and Chroma DB.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688)
![LangChain](https://img.shields.io/badge/LangChain-0.1%2B-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

RAG Research Assistant automatically ingests papers from arXiv, indexes them into a vector database, and answers natural-language questions with citation-backed responses that link directly back to the source page. It runs fully offline for local development and testing, or online with OpenAI models for production-quality answers.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [Getting Started](#getting-started)
- [Running the Assistant](#running-the-assistant)
- [API Reference](#api-reference)
- [Evaluation](#evaluation)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Features

| Capability | Description |
|---|---|
| arXiv Ingestion Pipeline | Automatically downloads 25+ papers matching a topic (default: `large language models RAG`) via the arXiv API |
| PDF Parsing & Chunking | Uses `PyPDFLoader` to extract text per page and chunk it with metadata (filename, page number, title) |
| Vector Search | Indexes document embeddings in Chroma DB for semantic retrieval |
| Citation-Backed Generation | Structured Pydantic outputs via `ChatOpenAI` produce answers with inline citations (`[1]`, `[2]`) mapped to exact source pages |
| Hybrid Offline / Online Mode | Runs offline out of the box using deterministic mock embeddings, or online with `text-embedding-3-small` and `gpt-4o-mini` |
| Evaluation Suite | Automated test queries reporting citation rate, retrieval hit rate, and answer validity |
| FastAPI Service | Documented REST API for queries, background ingestion, and document status |

## Architecture

```
arXiv API ──▶ Ingestion Pipeline ──▶ PDF Parser / Chunker ──▶ Chroma DB (embeddings)
                                                                    │
                                                                    ▼
                        User Query ──▶ FastAPI ──▶ Retriever ──▶ LLM (citation-grounded answer)
```

## Directory Structure

```
rag_research_assistant/
├── data/
│   ├── papers/         # Downloaded PDFs
│   └── db/             # Chroma database storage
├── src/
│   ├── app.py           # FastAPI API endpoints
│   ├── config.py        # Settings and directory configuration
│   ├── embeddings.py     # Embedding switcher (OpenAI vs. deterministic mock)
│   ├── ingestion.py      # arXiv query and indexing pipeline
│   ├── retrieval.py      # Query search and LLM response generation
│   └── eval.py           # Metrics evaluator
├── .env                 # Environment configuration
├── requirements.txt     # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- (Optional) An OpenAI API key for online mode

### Installation

```bash
git clone https://github.com/<your-username>/rag_research_assistant.git
cd rag_research_assistant

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

The assistant runs in **offline mode** by default when no API key is present. To enable online mode with OpenAI models, create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-...
```

## Running the Assistant

### 1. Ingest papers

Downloads and indexes research papers from arXiv:

```bash
python3 -m src.ingestion
```

In offline mode, this downloads the papers and builds index chunks using deterministic mock embeddings.

### 2. Launch the API

```bash
uvicorn src.app:app --reload
```

Visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Ask a question. Request: `{ "query": "What is RAG?" }`. Response: grounded answer with citation mappings (source index, file, title, page, snippet) |
| `POST` | `/ingest` | Triggers background download and indexing of new papers |
| `GET` | `/status` | Returns count of ingested papers and total database chunks |
| `GET` | `/documents` | Lists all downloaded PDFs |

## Evaluation

Run the built-in evaluation suite to measure retrieval and citation quality:

```bash
python3 -m src.eval
```

This reports citation rate, retrieval hit rate, and response validity across a set of test queries.

## Roadmap

- [ ] Support additional document sources beyond arXiv
- [ ] Add support for alternative vector stores
- [ ] Multi-turn conversational query support

## Contributing

Contributions are welcome. Please open an issue to discuss proposed changes before submitting a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes
4. Open a pull request

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
