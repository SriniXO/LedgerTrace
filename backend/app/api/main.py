"""LedgerTrace FastAPI app.

Run from backend/:  uvicorn app.api.main:app --reload
Interactive docs:   http://localhost:8000/docs
"""

from __future__ import annotations

import groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app import config
from app.llm.client import LLMConfigError, complete

app = FastAPI(title="LedgerTrace API", version="0.1.0")

PING_PROMPT = "Reply with exactly one word: pong"


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    llm_key_set: bool


class LLMTestResponse(BaseModel):
    reachable: bool
    model: str
    reply: str
    latency_ms: float


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Server is up. Makes no LLM call."""
    return HealthResponse(status="ok", llm_model=config.GROQ_MODEL, llm_key_set=bool(config.GROQ_API_KEY))


@app.get("/llm/test", response_model=LLMTestResponse)
def llm_test() -> LLMTestResponse:
    """Check the AI (Groq LLM) is reachable: sends one tiny prompt to Groq, never from the cache."""
    try:
        result = complete(PING_PROMPT, use_cache=False)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except groq.RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Groq rate limit hit after retries; try again later.") from exc
    except groq.APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Groq API error {exc.status_code}: {exc.message}") from exc
    except groq.APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Could not reach the Groq API.") from exc

    return LLMTestResponse(reachable=True, model=result.model, reply=result.text, latency_ms=result.latency_ms)
