import os
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional
from src.config import settings
from src.ingestion import ingest_papers, download_arxiv_papers
from src.retrieval import retrieve_and_generate, GroundedAnswer

app = FastAPI(
    title="RAG-Based Research Assistant",
    description="API for querying peer-reviewed research publications with structured inline citations.",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 5

class IngestRequest(BaseModel):
    query: Optional[str] = "large language models RAG"
    limit: Optional[int] = 25

class DocumentInfo(BaseModel):
    filename: str
    title: str
    size_bytes: int
    exists: bool

class StatusResponse(BaseModel):
    total_papers: int
    total_chunks: int
    db_initialized: bool

@app.get("/")
def read_root():
    return {
        "message": "Welcome to the RAG-Based Research Assistant API. Go to /docs for Swagger UI documentation."
    }

@app.post("/query", response_model=GroundedAnswer)
def query_endpoint(req: QueryRequest):
    # Check if vector db exists and has chunks
    try:
        from src.retrieval import get_vectorstore
        db = get_vectorstore()
        count = db._collection.count()
        if count == 0:
            raise HTTPException(status_code=400, detail="Vector database is empty. Please run ingestion first using POST /ingest.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Database not initialized: {e}. Please run ingestion first using POST /ingest.")

    try:
        answer = retrieve_and_generate(req.query, k=req.k)
        return answer
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
def trigger_ingestion(req: IngestRequest, background_tasks: BackgroundTasks):
    
    def run_pipeline():
        try:
            download_arxiv_papers(query=req.query, limit=req.limit)
            ingest_papers()
        except Exception as e:
            print(f"Background ingestion failed: {e}")
            
    background_tasks.add_task(run_pipeline)
    return {
        "status": "Ingestion task triggered in the background",
        "parameters": {
            "query": req.query,
            "limit": req.limit
        }
    }

@app.get("/status", response_model=StatusResponse)
def get_status():
    paper_files = list(settings.PAPERS_DIR.glob("*.pdf"))
    db_init = False
    chunk_count = 0
    try:
        from src.retrieval import get_vectorstore
        db = get_vectorstore()
        chunk_count = db._collection.count()
        db_init = True
    except Exception:
        pass
        
    return StatusResponse(
        total_papers=len(paper_files),
        total_chunks=chunk_count,
        db_initialized=db_init
    )

@app.get("/documents", response_model=List[DocumentInfo])
def list_documents():
    paper_files = list(settings.PAPERS_DIR.glob("*.pdf"))
    docs = []
    for f in paper_files:
        docs.append(DocumentInfo(
            filename=f.name,
            title=f.stem.replace("_", " "),
            size_bytes=f.stat().st_size,
            exists=True
        ))
    return docs
