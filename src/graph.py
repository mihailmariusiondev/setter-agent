"""The setter as a LangGraph StateGraph: model -> merge the lead -> pick the next question or the handoff -> compose the answer.
A model failure goes to the static answer instead. State comes in with the request and goes back out: the caller stores it.
Docs: https://langchain-ai.github.io/langgraph/concepts/low_level/ (StateGraph, conditional edges), https://langchain-ai.github.io/langgraph/how-tos/graph-api/ (configurable)."""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import Config
from models import Reply


class State(TypedDict, total=False):
    lang: str
    message: str
    history: list[dict]  # earlier turns: {"role": "user" | "assistant", "text": ...}
    lead: dict  # fields collected so far
    asked: list[str]  # questions already asked: never asked again, answered or dodged
    handed: bool  # the handoff already happened
    reply: Reply | None
    model: str
    question: str | None
    handoff: bool
    answer: str
    ok: bool


def next_ask(cfg: Config, lead: dict, asked: list[str]) -> str | None:
    """The first field of cfg.ask not known and not asked yet; the location only for a role that is not remote."""
    for k in cfg.ask:
        if lead.get(k) or k in asked or (k == "location" and lead.get("work_mode", "") in ("", "remote")):
            continue
        return k


def build(cfg: Config, answer):
    """answer(cfg, env, lang, history, message) -> (Reply, model name) or None; env travels in config["configurable"]."""

    async def think(s: State, config) -> State:
        got = await answer(cfg, config["configurable"].get("env"), s["lang"], s["history"], s["message"])
        return {"reply": got[0], "model": got[1]} if got else {"reply": None}  # the answer inside is already clean (llm.parse)

    def update(s: State) -> State:
        r, canned = s["reply"], cfg.canned[s["lang"]]
        text = r.answer
        lead = {**s["lead"], **{k: v for k, v in r.lead.model_dump().items() if v}}
        asked = list(s["asked"])
        nxt = next_ask(cfg, lead, asked)  # what is still missing, whatever the model answered: an off-topic message never ends the qualifying
        q = None if s["handed"] or text == canned.off else nxt
        wants = r.wants_handoff and not s["handed"]
        if wants:
            q = None if lead.get("contact") or "contact" in asked else "contact"  # asked to talk: no more questions, except for someone to write to
        handoff = not s["handed"] and any(lead.values()) and (bool(lead.get("contact")) or (q is None and (nxt is None or wants)))  # no empty lead goes out
        if q and not handoff:
            asked.append(q)
        tail = (canned.handoff if lead.get("contact") else canned.handoff_no_contact) if handoff else cfg.questions[s["lang"]][q] if q else ""
        return {"lead": lead, "asked": asked, "handoff": handoff, "ok": True, "answer": f"{text} {tail}".strip()}

    def fallback(s: State) -> State:
        return {"answer": cfg.canned[s["lang"]].static, "ok": False, "model": "static", "handoff": False}

    g = StateGraph(State)
    g.add_node("think", think)
    g.add_node("update", update)
    g.add_node("fallback", fallback)
    g.add_edge(START, "think")
    g.add_conditional_edges("think", lambda s: "update" if s["reply"] else "fallback")
    g.add_edge("update", END)
    g.add_edge("fallback", END)
    return g.compile()


async def run(compiled, env: Any, lang: str, message: str, history: list[dict], lead: dict, asked: list[str], handed: bool) -> dict:
    out = await compiled.ainvoke({"lang": lang, "message": message, "history": history, "lead": lead, "asked": asked, "handed": handed}, {"configurable": {"env": env}})
    return {"answer": out["answer"], "lead": out.get("lead", lead), "asked": out.get("asked", asked), "handoff": out["handoff"], "model": out["model"], "ok": out["ok"]}
