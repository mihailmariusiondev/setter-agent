"""The agent as a LangGraph StateGraph: retrieve -> grade -> answer from the chunks (good) or from the whole profile (weak retrieval); a model failure goes to a static answer.
Nothing is kept between requests: the caller owns the conversation.
Docs: https://langchain-ai.github.io/langgraph/concepts/low_level/ (StateGraph, conditional edges), https://langchain-ai.github.io/langgraph/how-tos/graph-api/ (configurable)."""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import Config
from index import Index


class State(TypedDict, total=False):
    lang: str
    message: str
    history: list[dict]  # earlier turns: {"role": "user" | "assistant", "text": ...}
    hits: list[dict]  # retrieved chunks, best first, each with its score
    good: bool  # the best chunk scored at least cfg.min_score
    answer: str | None
    model: str
    sources: list[str]  # the page [[id]]s of the chunks the answer was written from
    context: list[dict]  # the chunks the answer was written from: the pinned ones, then the retrieved ones
    mode: str  # "rag", "full" or "static"
    ok: bool


def build(cfg: Config, index: Index, embed, answer):
    """embed(cfg, env, text) -> vector or None; answer(cfg, env, lang, history, message, label, context) -> (text, model) or None; env travels in config["configurable"]."""

    async def retrieve(s: State, config) -> State:
        vec = await embed(cfg, config["configurable"].get("env"), s["message"])
        return {"hits": index.search(s["lang"], vec, cfg.k) if vec else []}  # no vector (every key failed): weak, so the whole profile answers

    def grade(s: State) -> State:
        return {"good": bool(s["hits"]) and s["hits"][0]["score"] >= cfg.min_score}

    async def generate(s: State, config, label: str, website: str, **out) -> State:
        got = await answer(cfg, config["configurable"].get("env"), s["lang"], s["history"], s["message"], label, website)
        return {"answer": got[0], "model": got[1], "ok": True, **out} if got else {"answer": None}

    async def from_chunks(s: State, config) -> State:
        got = {h["text"] for h in s["hits"]}
        pinned = [c for c in index.chunks if c["lang"] == s["lang"] and c["id"] in cfg.pin and c["text"] not in got]
        ctx = [*pinned, *s["hits"]]
        return await generate(s, config, "Website excerpts", "\n\n---\n\n".join(c["text"] for c in ctx), sources=list(dict.fromkeys(c["id"] for c in ctx)), context=ctx, mode="rag")

    async def from_profile(s: State, config) -> State:
        return await generate(s, config, "Website", cfg.profile[s["lang"]], sources=[], mode="full")

    def fallback(s: State) -> State:
        return {"answer": cfg.canned[s["lang"]].static, "ok": False, "model": "static", "sources": [], "mode": "static"}

    g = StateGraph(State)
    for name, node in [("retrieve", retrieve), ("grade", grade), ("from_chunks", from_chunks), ("from_profile", from_profile), ("fallback", fallback)]:
        g.add_node(name, node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", lambda s: "from_chunks" if s["good"] else "from_profile")
    for name in ("from_chunks", "from_profile"):
        g.add_conditional_edges(name, lambda s: END if s["answer"] else "fallback")
    g.add_edge("fallback", END)
    return g.compile()


async def run(compiled, env: Any, lang: str, message: str, history: list[dict]) -> dict:
    out = await compiled.ainvoke({"lang": lang, "message": message, "history": history}, {"configurable": {"env": env}})
    return {"answer": out["answer"], "sources": out["sources"], "context": out.get("context", []), "mode": out["mode"], "model": out["model"], "ok": out["ok"], "hits": out["hits"]}
