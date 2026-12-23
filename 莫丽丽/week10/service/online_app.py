"""HTTP and browser entry points for the online workbench."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from knowledge.online_rag import ask_online

app = FastAPI(title="联网年报投研工作台")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["auto", "web", "text", "graph", "both"] = "auto"
    codes: list[str] = Field(default_factory=list, max_length=10)
    years: list[str] = Field(default_factory=list, max_length=5)
    graph_op: Literal["", "chain", "listed", "related", "exists"] = ""
    evidence_only: bool = False


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "online.html")


@app.post("/ask")
def ask(request: AskRequest):
    try:
        return ask_online(**request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
