"""
FastAPI service for other agents to consume.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os

from agent.qa_agent import DocumentQAAgent
from models.schemas import QueryRequest, IngestRequest, AnswerResponse
from config import config

app = FastAPI(
    title="Document QA Agent Service",
    description="AI Agent for answering questions about documents with faithfulness monitoring",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent (lazy loading)
_agent = None

def get_agent():
    global _agent
    if _agent is None:
        _agent = DocumentQAAgent()
    return _agent


@app.get("/health")
async def health_check():
    return {"status": "healthy", "llm": config.llm_description}


@app.get("/status")
async def get_status():
    return get_agent().get_status()


@app.post("/ingest")
async def ingest_documents(request: IngestRequest):
    for path in request.file_paths:
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    metadata_list = get_agent().ingest_documents(request.file_paths)
    
    return {
        "success": True,
        "documents_ingested": len(metadata_list),
        "details": [
            {"filename": m.filename, "chunks": m.total_chunks}
            for m in metadata_list
        ]
    }


@app.post("/query", response_model=AnswerResponse)
async def query_documents(request: QueryRequest):
    agent = get_agent()
    
    if agent.vector_store.collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested. Please ingest documents first."
        )
    
    return agent.ask(
        question=request.question,
        top_k=request.top_k,
        require_high_confidence=request.require_high_confidence
    )


@app.post("/query/simple")
async def query_simple(question: str):
    response = get_agent().ask(question=question)
    
    return {
        "answer": response.answer,
        "confidence": response.faithfulness.overall_score,
        "is_reliable": response.faithfulness.overall_score >= 0.7,
        "source_count": len(response.sources)
    }