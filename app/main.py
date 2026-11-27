from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .agent import AgenticCopilot
from .knowledge_base import DOCS
from .retrieval import HybridRetriever
from .tools import ToolRegistry

retriever = HybridRetriever(DOCS)
tools = ToolRegistry(retriever)
agent = AgenticCopilot(tools)
app = FastAPI(title="AI Knowledge & Retrieval Service")


class AskRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)


@app.get("/health")
def health():
    return {"status": "ok", "tools": tools.names, "indexed_documents": len(DOCS)}


@app.post("/ask")
def ask(req: AskRequest):
    return agent.run(req.query, session_id=req.session_id)
