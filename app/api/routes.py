import asyncio

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.rag.chain import build_rag_chain
from app.rag.chunker import split_documents
from app.rag.loader import load_pdf_bytes
from app.rag.offline import build_lexical_retriever
from app.rag.vectorstore import build_vectorstore, get_retriever
from app.config import RETRIEVER_K, has_openai_api_key

router = APIRouter()
QUERY_TIMEOUT_SECONDS = 90

# Module-level singletons — reset on each ingest
_vectorstore = None
_retriever = None
_rag_chain = None
_mode = "openai"


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


class IngestResponse(BaseModel):
    message: str
    pages: int
    chunks: int


@router.get("/health")
async def health():
    api_key_configured = has_openai_api_key()
    return {
        "status": "ok",
        "document_loaded": _rag_chain is not None,
        "api_key_configured": api_key_configured,
        "mode": _mode if _rag_chain is not None else ("openai" if api_key_configured else "offline_demo"),
    }


@router.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    global _vectorstore, _retriever, _rag_chain, _mode

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    data = await file.read()
    try:
        documents = load_pdf_bytes(data, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    if not documents:
        raise HTTPException(status_code=400, detail="The PDF did not contain any readable pages.")

    chunks = await run_in_threadpool(split_documents, documents)
    if not chunks:
        raise HTTPException(status_code=400, detail="The PDF did not contain any extractable text.")

    use_openai = has_openai_api_key()
    try:
        if use_openai:
            vectorstore = await run_in_threadpool(build_vectorstore, chunks)
            retriever = get_retriever(vectorstore)
        else:
            vectorstore = None
            retriever = build_lexical_retriever(chunks)

        rag_chain = build_rag_chain(retriever, use_openai=use_openai)
    except Exception as exc:
        mode = "OpenAI" if use_openai else "offline demo"
        raise HTTPException(status_code=502, detail=f"Could not initialize {mode} RAG pipeline.") from exc

    _vectorstore = vectorstore
    _retriever = retriever
    _rag_chain = rag_chain
    _mode = "openai" if use_openai else "offline_demo"

    return IngestResponse(
        message=f"'{file.filename}' ingested successfully.",
        pages=len(documents),
        chunks=len(chunks),
    )


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if _rag_chain is None:
        raise HTTPException(status_code=400, detail="No document loaded. POST a PDF to /api/ingest first.")

    try:
        answer = await asyncio.wait_for(
            run_in_threadpool(_rag_chain.invoke, req.question),
            timeout=QUERY_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="The model request timed out. Try again, or use a shorter question.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not generate an answer: {exc}",
        ) from exc

    # Collect unique source pages for citation
    source_docs = await run_in_threadpool(_retriever.invoke, req.question)
    sources = []
    seen = set()
    for doc in source_docs[:RETRIEVER_K]:
        page = doc.metadata.get("page")
        page_label = f"p.{page + 1}" if isinstance(page, int) else "page unknown"
        source = f"{doc.metadata.get('source', 'unknown')} — {page_label}"
        if source not in seen:
            sources.append(source)
            seen.add(source)

    return QueryResponse(answer=answer, sources=sources)
