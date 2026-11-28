from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from app.research import research as run_research

app = FastAPI(title="Research Agent", version="0.1.0")


class ResearchRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "research-agent"}


@app.post("/research")
def research_endpoint(req: ResearchRequest) -> dict:
    return run_research(req.question)
