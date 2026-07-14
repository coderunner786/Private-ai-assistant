# Private AI Assistant

A **100% Offline, Bring-Your-Own-Data RAG Assistant** built with FastAPI, LangChain, ChromaDB, and Ollama (Llama 3.2).

This project lets you create a private AI expert over your own documents. Simply drop text files or PDFs into the `data/` folder, ingest them into the local vector database, and query the knowledge base through the API or built-in `index.html` frontend.

## Features

- Offline-first retrieval augmented generation (RAG)
- Local embeddings and vector search via ChromaDB
- FastAPI-powered API with CORS enabled
- Bring your own private `data/` for fully private document QA
- Local Llama 3.2 inference via Ollama
- Simple browser UI at `/`

## Requirements

- Python 3.13+
- `env` virtual environment (recommended)
- Ollama and a local Llama 3.2 model installed and running

## Install dependencies

Use the project virtual environment and install requirements:

```bash
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
```

If you already have a virtual environment, just activate it and run:

```bash
pip install -r requirements.txt
```

## Add your documents

Put any text files or PDFs into the `data/` folder.

Example:

- `data/sample_knowledge.txt`
- `data/my-notes.txt`
- `data/manual.pdf`

The ingestion pipeline reads files from `data/`, converts them into embeddings, and stores them in a persistent Chroma DB at `data/chroma_db`.

## Build the vector store

Run the ingestion script to process documents and persist the vector database:

```bash
python src\vector_store.py
```

If you add new documents later, re-run the same command to update the vector database.

## Run the API server

Start the FastAPI server locally with Uvicorn:

```bash
env\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Then open your browser at:

- `http://127.0.0.1:8000/` — built-in web UI
- `http://127.0.0.1:8000/health` — health check
- `http://127.0.0.1:8000/ask` — POST API endpoint

## Use the web UI

Open `http://127.0.0.1:8000/` in your browser to access the simple frontend. Ask a question and the app will query the private RAG assistant.

## API usage

Send a POST request to `/ask` with JSON body:

```json
{
  "question": "What is in the knowledge base?"
}
```

The response will include an `answer` field.

## Notes

- Keep your files in `data/` to maintain privacy.
- The local Ollama server must be running and accessible to the app.
- The app currently uses local Chroma persistence in `data/chroma_db`.

## License

This repository is for private use and experimentation.
