"""The HTTP face: POST /chat takes the visitor's message plus the conversation state and returns the answer plus the new state.
Nothing is stored here: the caller (the site's own Worker) keeps the lead, so this service stays stateless.
Docs: https://fastapi.tiangolo.com/tutorial/body/ (pydantic bodies), https://developers.cloudflare.com/workers/languages/python/packages/fastapi/ (env in request.scope)."""
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import graph
from config import Config
from models import Lead


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=2000)


class ChatIn(BaseModel):
    lang: str
    message: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default=[], max_length=12)
    lead: Lead = Lead()
    asked: list[str] = Field(default=[], max_length=20)
    handed: bool = False  # the handoff already happened in this conversation


class ChatOut(BaseModel):
    answer: str
    lead: Lead
    asked: list[str]
    handoff: bool  # true once: on the turn that ends the qualifying
    model: str  # the model that answered, or "static"
    ok: bool  # false when every model failed


def create_app(cfg: Config, answer) -> FastAPI:
    compiled = graph.build(cfg, answer)
    app = FastAPI(title="setter-agent")

    @app.post("/chat", response_model=ChatOut)
    async def chat(body: ChatIn, request: Request):
        if body.lang not in cfg.profile:
            raise HTTPException(422, f"unknown lang {body.lang!r}")
        known = {k: v for k, v in body.lead.model_dump().items() if v}
        return await graph.run(compiled, request.scope.get("env"), body.lang, body.message, [t.model_dump() for t in body.history], known, body.asked, body.handed)

    return app
