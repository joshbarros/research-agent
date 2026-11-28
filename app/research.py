from __future__ import annotations

import re

import httpx

from app.config import settings
from app.retriever import retriever


def _chat(prompt: str, max_tokens: int = 350) -> str:
    with httpx.Client(timeout=30) as client:
        resp = client.post(
            f"{settings.openrouter_base}/chat/completions",
            headers={
                "authorization": f"Bearer {settings.openrouter_api_key}",
                "content-type": "application/json",
            },
            json={
                "model": settings.openrouter_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def plan(question: str) -> list[str]:
    if settings.llm_enabled:
        try:
            out = _chat(
                f"Break this research question into 2-3 short sub-questions, one per line, no numbering:\n{question}",
                max_tokens=150,
            )
            subs = [ln.strip("-*• ").strip() for ln in out.splitlines() if ln.strip()]
            if subs:
                return subs[:3]
        except Exception:  # noqa: BLE001
            pass
    parts = [p.strip() for p in re.split(r"\band\b|;|\?|,", question) if p.strip()]
    return parts[:3] or [question.strip()]


def gather(sub_questions: list[str]) -> list[dict]:
    return [
        {"sub_question": sq, "evidence": retriever.search(sq, k=2)}
        for sq in sub_questions
    ]


def research(question: str) -> dict:
    sub_questions = plan(question)
    steps = gather(sub_questions)

    seen: dict[str, dict] = {}
    for step in steps:
        for h in step["evidence"]:
            seen[h["id"]] = h
    hits = list(seen.values())

    if settings.llm_enabled and hits:
        try:
            ctx = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
            answer = _chat(
                f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer concisely, citing [id] for every claim.",
                max_tokens=350,
            )
            return {
                "question": question,
                "answer": answer,
                "steps": steps,
                "citations": [h["id"] for h in hits],
                "mode": "llm",
            }
        except Exception:  # noqa: BLE001
            pass

    answer = hits[0]["text"] if hits else "No evidence found."
    return {
        "question": question,
        "answer": answer,
        "steps": steps,
        "citations": [h["id"] for h in hits],
        "mode": "fallback",
    }
