# Research Agent

A **multi-step research agent**: plan sub-questions → gather evidence → synthesize a cited answer.

![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://github.com/joshbarros/research-agent/actions/workflows/ci.yml/badge.svg)

## What it does

1. **Plan** — breaks the question into 2–3 sub-questions (LLM, with a heuristic fallback).
2. **Gather** — retrieves evidence per sub-question (BM25).
3. **Synthesize** — combines evidence into one cautious, cited answer via OpenRouter.

Unlike plain RAG, the agent exposes its **steps** — you can see what it asked and what it found.

## API

```
POST /research  { "question": "..." }
→ { answer, steps:[{sub_question, evidence}], citations, mode }
```

## Run

```bash
cp .env.example .env   # add OPENROUTER_API_KEY
uv run uvicorn app.main:app --reload --port 8000
curl -X POST localhost:8000/research -H 'content-type: application/json' \
  -d '{"question":"What is hybrid search and why does naive RAG fail?"}'
```

No key? It still plans and gathers, and returns the top evidence as the answer (`mode: fallback`).
