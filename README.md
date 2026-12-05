# RAG Pipeline with Hybrid Search

A local-first reference application for searching company documents and answering questions with source citations. It includes a FastAPI backend, a browser UI, hybrid retrieval, a reranker, and Docker deployment files.

## Start on Windows

1. Install Python 3.11 or newer.
2. Open PowerShell in this folder and run:

   ```powershell
   .\run.ps1
   ```

3. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).
4. Choose **Load sample documents**, or upload your own files.
5. Ask a question in the box at the bottom. Click a `[S1]` citation to jump to its retrieved passage.

The first start installs Python packages and downloads the embedding and reranker models. Files and the local Qdrant index are stored in `data/`. The sample documents are fictional.

## What is included

- **Ingestion:** PDF, DOCX, PPTX, XLSX, CSV, HTML, Markdown, and plain text extraction. PDF, slide, sheet, and CSV row locations are retained for citations.
- **Chunking:** Overlapping text chunks with source locations.
- **Hybrid retrieval:** Dense embeddings in Qdrant plus SQLite FTS5 BM25 keyword search, combined with reciprocal-rank fusion.
- **Reranking:** FastEmbed cross-encoder reranks the combined candidate list. If that model cannot load, retrieval falls back to the hybrid ranking and reports the error in `/api/health`.
- **Answers:** Configure OpenAI, Anthropic, or an OpenAI-compatible Ollama endpoint. Without a provider, the app returns cited passages instead of a generated answer.
- **Citation checks:** The API removes citation labels that do not map to retrieved source IDs. Source cards show the exact indexed passage returned by retrieval. This verifies reference integrity; it does not independently prove that every generated claim is semantically entailed by its passage.
- **API and UI:** Upload, list, delete, demo loading, health, and ask endpoints are available under `/api`; interactive API docs are at `/docs`.
- **Persistence:** Qdrant local mode plus a SQLite document catalog for a single local process. Docker Compose runs Qdrant as a separate service.

## Answer model configuration

Copy `.env.example` to `.env` if you want to change settings. To use OpenAI, set:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-6.2-sol
```

Or use Anthropic:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
ANTHROPIC_MODEL=claude-sonnet-5
```

For a local Ollama server, use `LLM_PROVIDER=ollama` and set `OLLAMA_MODEL` and `OLLAMA_BASE_URL`. With `LLM_PROVIDER=none`, document text is not sent to an answer-generation API. The embedding and reranker models run locally after their initial download. When OpenAI or Anthropic is enabled, the question and retrieved text passages are sent to that provider for answer generation.

## Run with Docker

After installing Docker Desktop, run:

```powershell
docker compose up --build
```

The app is available at `http://127.0.0.1:8000`. Compose keeps app data and Qdrant data in named volumes. For an OpenAI/Anthropic provider or a shared API key, set the corresponding variables in `.env` before starting Compose. For Ollama from Docker Desktop, use `OLLAMA_BASE_URL=http://host.docker.internal:11434/v1`.

## API examples

```powershell
# Health and index counts
Invoke-RestMethod http://127.0.0.1:8000/api/health

# Load the fictional sample policy documents
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/demo/load

# Ask a question
$body = @{ question = "How far ahead should vacation be requested?"; top_k = 5 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/ask -ContentType "application/json" -Body $body
```

Upload uses `POST /api/documents` with multipart form field `files`. Delete a document with `DELETE /api/documents/{id}`. After changing the embedding model or Qdrant collection in `.env`, restart and call `POST /api/reindex` to rebuild vector points from stored chunks.

## Settings

The most useful environment variables are listed in `.env.example`: Qdrant connection and collection, embedding and reranker models, chunk size and overlap, upload limit, LLM provider and model, demo mode, and the optional shared API key. Existing vectors must be rebuilt into a new collection if you change to an embedding model with a different vector size.

The optional `RAG_API_KEY` protects `/api/*` endpoints except `/api/health`; enter it in the gear menu in the browser. The app binds to localhost in the PowerShell and Compose defaults.

## Before an organization-wide deployment

This is a runnable reference app, not a completed enterprise identity or document-permission system. Before exposing it to a team, add SSO and per-user document access, TLS and secret management, resource limits, backups, monitoring, and an evaluation set for retrieval and answer quality. The current API key is shared by all users, and access control does not filter retrieval by user or group. Enable an LLM provider only after deciding whether its data handling meets your company's requirements.
# RAG-Pipeline-With-Hybrid-Search
