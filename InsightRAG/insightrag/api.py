"""FastAPI backend.

    uvicorn insightrag.api:app --reload
    open http://localhost:8000/docs
"""
from __future__ import annotations

import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .loaders import DOC_SUFFIXES, TABLE_SUFFIXES
from .service import Analyst

app = FastAPI(title="InsightRAG", version=__version__,
              description="Agentic RAG data analyst: SQL over your data + hybrid search over your documents.")


@lru_cache(maxsize=1)
def get_analyst() -> Analyst:
    return Analyst()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Why did West region sales drop in August 2025?"])
    thread_id: str | None = Field(default=None, description="Reuse to ask follow-up questions")


@app.get("/health")
def health() -> dict:
    a = get_analyst()
    return {"status": "ok", "version": __version__, "database": a.kb.dialect,
            "model": f"{a.settings.llm_provider}:{a.settings.llm_model}", "tables": a.kb.table_names()}


@app.get("/tables")
def tables() -> list[dict]:
    return get_analyst().kb.profiles()


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    a = get_analyst()
    if not a.kb.table_names():
        raise HTTPException(400, "No data loaded. POST /demo or /upload first.")
    return a.ask(req.question, thread_id=req.thread_id).to_dict()


@app.post("/demo")
def load_demo() -> dict:
    return get_analyst().load_demo(log=lambda *_: None)


@app.post("/upload")
def upload(files: list[UploadFile] = File(...)) -> dict:
    allowed = TABLE_SUFFIXES | DOC_SUFFIXES
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            name = Path(f.filename or "upload").name
            if Path(name).suffix.lower() not in allowed:
                raise HTTPException(400, f"Unsupported file type: {name}")
            dest = Path(tmp) / name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(dest)
        return get_analyst().ingest(paths, log=lambda *_: None)
