# RAG Document Q&A

Ask questions about your PDFs and get answers that point to the source file and page.

## Features

- **Hybrid retrieval:** dense vectors and BM25 keyword search, combined with Reciprocal Rank Fusion
- **Reranking:** a cross-encoder reorders the top 20 candidates
- **Page citations:** passages are numbered and labelled with file name and page
- **Fallback:** the model is told to answer "I don't know" when the context lacks the answer
- **Event-driven workflows:** Inngest runs ingestion and querying as separate steps, with throttling and rate limiting on ingestion
- **Retrieval evaluation:** compares dense, hybrid and reranked search using hit rate@5 and MRR

## How it works

```text
Ingest:  PDF -> chunks (with page numbers) -> dense + BM25 vectors -> Qdrant

Query:   Question -> hybrid search (Qdrant) -> rerank -> LLM -> answer with citations
```

## Tech stack

Python, FastAPI, Streamlit, Inngest, Qdrant, FastEmbed, LlamaIndex, OpenAI (`text-embedding-3-large`, `gpt-4o-mini`)

## Setup

You need Python 3.13, Docker, Node.js and an OpenAI API key.

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file:

```
OPENAI_API_KEY=your-key-here
```

## Run

Use a separate terminal for each command, with the virtual environment activated for the Python ones.

```powershell
docker run -p 6333:6333 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant
uvicorn main:app
streamlit run streamlit_app.py
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

Upload a PDF in the Streamlit page, then ask a question.

## Evaluation

`eval_set.json` is a sample based on the paper *Attention Is All You Need*. Ingest that PDF, then run:

```powershell
python evaluate.py
```

To use your own document, replace the questions. Each `expected` value must be a phrase that appears in the PDF.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Inngest functions and FastAPI app |
| `data_loader.py` | PDF loading, chunking and embeddings |
| `vector_db.py` | Hybrid search and reranking |
| `custom_types.py` | Pydantic models |
| `streamlit_app.py` | Web interface |
| `evaluate.py` | Retrieval evaluation |
