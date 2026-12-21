"""The HTTP face: POST /chat takes the visitor's message plus the conversation so far and returns the answer. Nothing is stored here.
Docs: https://fastapi.tiangolo.com/tutorial/body/ (pydantic bodies), https://developers.cloudflare.com/workers/languages/python/packages/fastapi/ (env in request.scope)."""
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import graph
from config import Config
from index import Index


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=2000)


class ChatIn(BaseModel):
    lang: str
    message: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default=[], max_length=12)


class ChatOut(BaseModel):
    answer: str
    sources: list[str]  # page ids of the chunks the answer came from (empty when it came from the whole profile)
    mode: Literal["rag", "full", "static"]
    model: str  # the model that answered, or "static"
    ok: bool  # false when every model failed


def create_app(cfg: Config, index: Index, embed, answer) -> FastAPI:
    compiled = graph.build(cfg, index, embed, answer)
    app = FastAPI(title="setter-agent")

    @app.post("/chat", response_model=ChatOut)
    async def chat(body: ChatIn, request: Request):
        if body.lang not in cfg.profile:
            raise HTTPException(422, f"unknown lang {body.lang!r}")
        return await graph.run(compiled, request.scope.get("env"), body.lang, body.message, [t.model_dump() for t in body.history])

    return app
