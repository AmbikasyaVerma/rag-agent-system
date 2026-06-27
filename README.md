# RAG Agent System

An agent-based Retrieval Augmented Generation system that combines local PDF retrieval, calculator capabilities, and web search in a LangGraph ReAct agent powered by Groq.

> Educational use only: medical responses from this project are informational and are not a substitute for professional medical advice.

## Project Overview

RAG Agent System demonstrates how a language model can choose tools before answering. The agent can search a local medical PDF vector store, perform calculations, or use web search for current and external information. It is intentionally separated from the basic chatbot project so it can evolve as its own repository.

## Features

- LangGraph ReAct agent workflow.
- Local RAG tool backed by ChromaDB.
- Calculator tool for math questions.
- DuckDuckGo web search tool for current or external facts.
- Groq LLM integration through LangChain.
- Hugging Face sentence-transformer embeddings.
- Safe environment variable workflow using `.env.example`.
- Independent repository structure for GitHub publishing.

## Architecture

1. `ingest.py` loads a local PDF from `data/cancer.pdf`.
2. The PDF is split into chunks and embedded with `sentence-transformers/all-MiniLM-L6-v2`.
3. Chunks are persisted in a local Chroma database.
4. `rag_agent.py` exposes PDF search as a LangChain tool.
5. The agent also exposes calculator and web search tools.
6. LangGraph coordinates tool use through a ReAct-style workflow.
7. `ChatGroq` produces the final response from tool outputs.

## Technologies Used

- Python
- LangChain
- LangGraph
- LangChain Community
- LangChain Groq
- ChromaDB
- Sentence Transformers
- DuckDuckGo Search
- PyPDF
- python-dotenv

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variable Setup

Create a local `.env` file from the provided template:

```bash
copy .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The `.env` file is ignored by Git and should never be committed.

## Usage

Place a local PDF at `data/cancer.pdf`, then build the vector database:

```bash
python ingest.py
```

Run the agent:

```bash
python rag_agent.py
```

Ask questions about the PDF, math, or current information. The agent will choose a tool before answering.

## Example Queries

- What does the PDF say about cancer symptoms?
- Summarize the prevention guidance in the document.
- Calculate 18 percent of 240.
- Search the web for recent medical AI news.
- If the PDF does not mention a topic, find current information online.

## Folder Structure

```text
rag-agent-system/
  rag_agent.py        # LangGraph agent with PDF search, calculator, and web search tools
  ingest.py           # Builds a local Chroma vector database from data/cancer.pdf
  requirements.txt    # Minimal runtime dependencies
  .env.example        # Safe environment variable template
  .gitignore          # Excludes secrets, caches, virtualenvs, and local databases
  data/
    .gitkeep          # Keeps the data folder without committing private PDFs
```

## Security Note

The calculator currently uses Python expression evaluation. Replace it with a safe expression parser before exposing this agent to untrusted users.

## Future Improvements

- Replace calculator evaluation with a safe parser.
- Add source citations and page numbers for PDF answers.
- Add tool-specific error handling and timeouts.
- Add automated tests for each tool.
- Add configurable model and retrieval settings.
- Add structured logging for agent tool calls.