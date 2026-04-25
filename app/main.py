"""FastAPI chatbot backend backed by an open-source LLM served via Ollama."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import LLMClient, LLMError

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5:0.5b")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a concise, helpful assistant.",
)
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
AUTO_PULL_MODEL = os.getenv("AUTO_PULL_MODEL", "1") == "1"

STATIC_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="MyChatBot", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = LLMClient(base_url=OLLAMA_URL, model=MODEL_NAME, timeout=REQUEST_TIMEOUT)


@app.on_event("startup")
def _ensure_model() -> None:
    if not AUTO_PULL_MODEL:
        return
    if llm.has_model():
        print(f"[startup] model {MODEL_NAME!r} already present", flush=True)
        return
    print(f"[startup] pulling model {MODEL_NAME!r} ...", flush=True)
    try:
        llm.pull_model()
        print(f"[startup] model {MODEL_NAME!r} ready", flush=True)
    except LLMError as e:
        # Don't crash the API; /api/health will still respond.
        # /api/chat will surface the failure as 502 until the model is available.
        print(f"[startup] WARNING: could not pull model: {e}", flush=True)


class Message(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1, max_length=50)


class ChatResponse(BaseModel):
    reply: str
    model: str


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    payload = [{"role": "system", "content": SYSTEM_PROMPT}]
    payload.extend(m.model_dump() for m in req.messages)
    try:
        reply = llm.chat(payload)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return ChatResponse(reply=reply, model=MODEL_NAME)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")
