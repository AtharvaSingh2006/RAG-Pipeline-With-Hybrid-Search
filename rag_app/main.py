"""FastAPI application: upload, index, search, ask, and cite company documents."""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .documents import NoTextFoundError, UnsupportedDocumentError
from .index import HybridIndex
from .llm import LLMError, generate_answer, verify_citations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
DEMO_DIR = Path(__file__).parent.parent / "demo_docs"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.index = HybridIndex(settings)
    log.info("Hybrid RAG ready; data stored in %s", settings.data_dir.resolve())
    yield
    app.state.index.close()


app = FastAPI(
    title="Hybrid RAG",
    version="0.1.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    settings = get_settings()
    if settings.rag_api_key and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        supplied = request.headers.get("x-api-key", "")
        authorization = request.headers.get("authorization", "")
        if not supplied and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if supplied != settings.rag_api_key:
            return JSONResponse(status_code=401, content={"detail": "A valid API key is required."})
    return await call_next(request)


def _index(request: Request) -> HybridIndex:
    return request.app.state.index


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    index = _index(request)
    settings = request.app.state.settings
    return {
        "status": "ok",
        "app": settings.app_name,
        "documents": index.stats(),
        "models": index.model_status(),
        "answer_provider": settings.llm_provider,
        "answer_provider_configured": (
            settings.llm_provider == "none"
            or settings.llm_provider == "ollama"
            or (settings.llm_provider == "openai" and bool(settings.openai_api_key))
            or (settings.llm_provider == "anthropic" and bool(settings.anthropic_api_key))
        ),
        "demo_enabled": settings.demo_enabled,
        "api_key_required": bool(settings.rag_api_key),
    }


@app.get("/api/documents")
async def list_documents(request: Request) -> dict[str, Any]:
    index = _index(request)
    documents = await run_in_threadpool(index.list_documents)
    return {"documents": documents, "count": len(documents)}


@app.post("/api/documents")
async def upload_documents(
    request: Request,
    files: Annotated[list[UploadFile], File(description="Documents to index")],
) -> dict[str, Any]:
    settings = request.app.state.settings
    if len(files) > 10:
        raise HTTPException(413, "Upload up to 10 files per request.")
    max_bytes = settings.upload_max_mb * 1024 * 1024
    indexed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    index = _index(request)

    for upload in files:
        filename = upload.filename or "document"
        try:
            data = await upload.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise HTTPException(413, f"{filename} is larger than the {settings.upload_max_mb} MB limit.")
            result = await run_in_threadpool(index.ingest, filename, data, upload.content_type)
            indexed.append(result)
        except HTTPException as exc:
            errors.append({"filename": filename, "error": str(exc.detail)})
        except (UnsupportedDocumentError, NoTextFoundError, ValueError) as exc:
            errors.append({"filename": filename, "error": str(exc)})
        except Exception as exc:
            log.exception("Failed to index uploaded document %s", filename)
            errors.append({"filename": filename, "error": "Indexing failed. Check the server log for details."})
        finally:
            await upload.close()

    return {"indexed": indexed, "errors": errors}


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str, request: Request) -> dict[str, Any]:
    deleted = await run_in_threadpool(_index(request).delete_document, document_id)
    if not deleted:
        raise HTTPException(404, "Document not found.")
    return {"deleted": True, "id": document_id}


@app.post("/api/reindex")
async def reindex_documents(request: Request) -> dict[str, Any]:
    result = await run_in_threadpool(_index(request).reindex_all)
    return {"reindexed": result}


@app.post("/api/ask")
async def ask(payload: AskRequest, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    index = _index(request)
    retrieved = await run_in_threadpool(
        index.retrieve, payload.question.strip(), payload.top_k or settings.default_top_k
    )

    max_dense = max((item.get("dense_score") or 0.0 for item in retrieved), default=0.0)
    has_lexical_hit = any(item.get("lexical_rank") for item in retrieved)
    if not retrieved or (not has_lexical_hit and max_dense < 0.28):
        return {
            "answer": "I couldn't find enough relevant evidence in the indexed documents to answer that.",
            "provider": "none",
            "abstained": True,
            "citations": [],
            "sources": [],
            "retrieval": {"dense_max_score": max_dense, "lexical_hit": has_lexical_hit},
        }

    sources = []
    for number, item in enumerate(retrieved, start=1):
        source = dict(item)
        source["source_id"] = f"S{number}"
        sources.append(source)

    try:
        answer, provider = await run_in_threadpool(generate_answer, payload.question.strip(), sources, settings)
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
    answer, cited_ids = verify_citations(answer, sources)
    citation_lookup = {source["source_id"]: source for source in sources}
    citations = [
        {
            "source_id": source_id,
            "document_id": citation_lookup[source_id]["document_id"],
            "filename": citation_lookup[source_id]["filename"],
            "locator": citation_lookup[source_id]["locator"],
        }
        for source_id in cited_ids
    ]
    abstained = any(
        phrase in answer.lower()
        for phrase in (
            "not enough information", "don't have enough", "do not have enough", "can't find",
            "cannot find", "couldn't find enough", "do not contain enough", "not in the indexed documents",
            "not in the provided context", "i don't know", "i do not know",
        )
    )
    return {
        "answer": answer,
        "provider": provider,
        "abstained": abstained,
        "citations": citations,
        "sources": [
            {
                "source_id": source["source_id"],
                "document_id": source["document_id"],
                "filename": source["filename"],
                "locator": source["locator"],
                "content": source["content"],
                "dense_score": source.get("dense_score"),
                "lexical_rank": source.get("lexical_rank"),
                "hybrid_score": source.get("hybrid_score"),
                "rerank_score": source.get("rerank_score"),
                "cited": source["source_id"] in cited_ids,
            }
            for source in sources
        ],
        "retrieval": {"dense_max_score": max_dense, "lexical_hit": has_lexical_hit},
    }


@app.post("/api/demo/load")
async def load_demo_documents(request: Request) -> dict[str, Any]:
    if not request.app.state.settings.demo_enabled:
        raise HTTPException(404, "Demo loading is disabled.")
    files = sorted(DEMO_DIR.glob("*.md"))
    index = _index(request)
    results = []
    for path in files:
        result = await run_in_threadpool(index.ingest, path.name, path.read_bytes(), "text/markdown")
        results.append(result)
    return {"indexed": results, "count": len(results)}


@app.get("/static/{filename}", include_in_schema=False)
async def static_file(filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", filename):
        raise HTTPException(404, "File not found.")
    path = STATIC_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "File not found.")
    return FileResponse(path)
