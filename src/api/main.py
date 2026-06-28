"""
SeedSense FastAPI Backend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import sys
import os
sys.path.insert(0, "/app/src/rag")
sys.path.insert(0, "src/rag")

app = FastAPI(
    title="SeedSense API",
    description="RAG-powered agricultural assistant for NO.5 and Bejo Seeds distributors",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load RAG on startup
rag = None

@app.on_event("startup")
async def startup():
    global rag
    print("Initializing SeedSense RAG pipeline...")
    from pipeline import SeedSenseRAG
    from knowledge_base import get_all_documents
    rag = SeedSenseRAG()
    if not rag.load_index():
        docs = get_all_documents()
        rag.build_index(docs)
    print("RAG pipeline ready!")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    retrieved_chunks: int

@app.get("/")
def root():
    return {"message": "SeedSense API", "status": "running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "rag_loaded": rag is not None}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready")
    try:
        result = rag.query(req.question, top_k=req.top_k)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
def list_documents():
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready")
    return {
        "total_documents": len(rag.documents),
        "titles": [m["title"] for m in rag.metadata]
    }

@app.post("/rebuild-index")
def rebuild_index():
    global rag
    from knowledge_base import get_all_documents
    docs = get_all_documents()
    count = rag.build_index(docs)
    return {"message": f"Index rebuilt with {count} vectors"}
