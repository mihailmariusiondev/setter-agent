"""Offline suite: the embedding and answer models are replaced by scripts, the network by a fake post(). Run: uv run pytest"""
import json
import tomllib
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import build_index
import config
import embed as emb
import index
import llm
from app import create_app

CFG = config.load(config.EXAMPLE).model_copy(update={"dims": 3, "min_score": 0.6, "k": 2})  # never the deployment's own config.json; 3 dims keep the vectors readable
CHUNKS = [
    {"id": "e-acme", "lang": "en", "path": "Experience", "text": "### Backend Engineer\n\nAcme built billing in Python.", "v": [1.0, 0.0, 0.0]},
    {"id": "e-globex", "lang": "en", "path": "Experience", "text": "### Software Engineer\n\nGlobex moved a monolith to AWS.", "v": [0.0, 1.0, 0.0]},
    {"id": "contact", "lang": "en", "path": "", "text": "## Contact\n\nada@example.com", "v": [0.0, 0.0, 1.0]},
    {"id": "e-acme", "lang": "es", "path": "Experiencia", "text": "### Desarrolladora\n\nAcme", "v": [1.0, 0.0, 0.0]},
]
INDEX = index.Index({"model": CFG.models["embedding"], "dims": 3, "chunks": CHUNKS})
ABOUT_ACME, ABOUT_NOTHING = [0.9, 0.1, 0.0], [0.4, 0.4, 0.4]  # query vectors: close to one chunk, close to none


class Chat:
    """The real app and graph with a scripted embedder and answerer; records what the answerer was given."""

    def __init__(self, vec=ABOUT_ACME, text="Ada built the billing API in Python."):
        self.vec, self.text, self.calls = vec, text, []
        self.http = TestClient(create_app(CFG, INDEX, self.embed, self.model))

    async def embed(self, cfg, env, text):
        return self.vec

    async def model(self, cfg, env, lang, history, message, label, context):
        self.calls.append((label, context, history, message))
        return (self.text, "fake") if self.text else None

    def say(self, message, lang="en", history=()):
        return self.http.post("/chat", json={"lang": lang, "message": message, "history": list(history)}).json()


# --- retrieval and the graph ---
def test_good_retrieval_answers_from_the_chunks_only():
    chat = Chat()
    out = chat.say("Does she know Python?")
    assert out == {"answer": "Ada built the billing API in Python.", "sources": ["e-acme", "e-globex"], "mode": "rag", "model": "fake", "ok": True}
    label, context, _, message = chat.calls[0]
    assert "Acme built billing" in context and "Globex" in context and "ada@example.com" not in context and "Ada Example" not in context  # k=2, English chunks only
    assert message == "Does she know Python?"


def test_pinned_chunks_always_go_with_the_retrieved_ones_once():
    pinned = CFG.model_copy(update={"pin": ["contact"]})
    chat = Chat()
    chat.http = TestClient(create_app(pinned, INDEX, chat.embed, chat.model))
    out = chat.say("Python?")  # retrieved: e-acme, e-globex; the contact chunk is far from the query but pinned, and comes first
    assert out["sources"] == ["contact", "e-acme", "e-globex"] and chat.calls[0][1].startswith("## Contact")
    chat = Chat(vec=[0.1, 0.1, 0.99])  # now the contact chunk is retrieved too: not sent twice
    chat.http = TestClient(create_app(pinned, INDEX, chat.embed, chat.model))
    assert chat.say("How do I reach her?")["sources"] == ["contact", "e-acme"] and chat.calls[0][1].count("ada@example.com") == 1


def test_weak_retrieval_falls_back_to_the_whole_profile():
    chat = Chat(vec=ABOUT_NOTHING)  # best cosine 0.58 < min_score
    out = chat.say("Does she know Kubernetes?")
    assert out["mode"] == "full" and out["sources"] == [] and out["ok"]
    assert chat.calls[0][1] == CFG.profile["en"]


def test_the_threshold_is_the_best_score():
    assert Chat(vec=[0.6, 0.0, 0.0]).say("q")["mode"] == "rag"  # best cosine 0.6 = min_score: good
    assert Chat(vec=[0.59, 0.0, 0.0]).say("q")["mode"] == "full"


def test_no_query_vector_means_the_whole_profile():
    chat = Chat(vec=None)
    assert chat.say("Python?")["mode"] == "full" and chat.calls[0][1] == CFG.profile["en"]


def test_model_failure_gives_the_static_answer():
    out = Chat(text=None).say("Python?")
    assert out == {"answer": CFG.canned["en"].static, "sources": [], "mode": "static", "model": "static", "ok": False}


def test_history_reaches_the_answerer_and_the_reply_has_no_lead_or_handoff():
    chat = Chat()
    out = chat.say("And her English?", history=[{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello"}])
    assert chat.calls[0][2] == [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello"}]
    assert not {"lead", "asked", "handoff"} & out.keys()


def test_bad_lang_and_bad_body_are_refused():
    http = Chat().http
    assert http.post("/chat", json={"lang": "xx", "message": "hi"}).status_code == 422
    assert http.post("/chat", json={"lang": "en", "message": ""}).status_code == 422


def test_search_ranks_by_cosine_within_the_language():
    assert [(c["id"], round(c["score"], 2)) for c in INDEX.search("en", [0.0, 0.8, 0.6], 3)] == [("e-globex", 0.8), ("contact", 0.6), ("e-acme", 0.0)]
    assert [c["lang"] for c in INDEX.search("es", [1.0, 0.0, 0.0], 3)] == ["es"]


def test_the_index_must_match_the_configured_embedding():
    for data in [{"model": "other", "dims": 3, "chunks": CHUNKS}, {"model": CFG.models["embedding"], "dims": 4, "chunks": CHUNKS}, {"model": CFG.models["embedding"], "dims": 3, "chunks": [{**CHUNKS[0], "v": [1.0]}]}]:
        with pytest.raises(ValueError, match="rebuild"):
            index.Index(data).check(CFG)
    assert index.Index({"model": CFG.models["embedding"], "dims": 3, "chunks": CHUNKS}).check(CFG)


def test_the_shipped_example_index_matches_the_example_config_and_page():
    cfg = config.load(config.EXAMPLE)
    shipped = index.load(config.INDEX_EXAMPLE, cfg)
    page = Path(__file__).parent.parent / "examples"
    built = build_index.chunks("en", (page / "ada.en.md").read_text(), json.loads((page / "ada.ids.json").read_text()))
    assert [(c["id"], c["text"]) for c in shipped.chunks] == [(c["id"], c["text"]) for c in built]  # rebuild with scripts/build_index.py when the page changes
    assert cfg.profile["en"] == (page / "ada.en.md").read_text()


# --- the index build ---
def test_build_tags_chunks_with_page_ids_and_embeds_them():
    page = Path(__file__).parent.parent / "examples" / "ada.en.md"
    seen = []
    data = build_index.build({"en": page.read_text()}, json.loads(page.with_name("ada.ids.json").read_text()), lambda t: seen.append(t) or [0.6, 0.8], "m", 2)
    assert (data["model"], data["dims"]) == ("m", 2) and all(c["v"] == [0.6, 0.8] and c["lang"] == "en" for c in data["chunks"])
    assert [c["id"] for c in data["chunks"]] == ["top", "summary", "e-acme", "e-globex", "projects", "skills", "skills", "education"]  # heading-only nodes are dropped
    assert seen[2].startswith("title: Ada Example > Experience | text: ### Backend Engineer") and seen[0].startswith("title: none | text: # Ada Example")
    extra = build_index.chunks("en", "## Experience\n\n### Job at Acme Corp\n\n- Built billing in Python for the whole team.", [["Acme", "e-acme", "experience"]])
    assert [(c["id"], c["also"]) for c in extra] == [("e-acme", ["experience"])]  # a chunk can carry its section id too
    assert build_index.chunks("en", "# T\n\n## Left over heading\n\nSome words here that make a chunk long enough.", [])[0]["id"] == "left-over-heading"  # no rule: the heading's slug


def test_embedding_helpers():
    assert emb.query_text("hi") == "task: question answering | query: hi" and emb.body("x", 256)["output_dimensionality"] == 256
    with pytest.raises(ValueError):
        emb.vector({"embedding": {"values": [3.0, 4.0]}}, 2)  # not unit length
    with pytest.raises(ValueError):
        emb.vector({"embedding": {"values": [1.0, 0.0]}}, 3)
    assert emb.vector({"embedding": {"values": [0.6, 0.8]}}, 2) == [0.6, 0.8]


# --- llm.py: prompt, providers, keys, with post() faked ---
def test_questions_and_guarded_sentences_are_dropped():
    assert llm.parse(CFG, "**Ada** built it. Ada founded Acme. Want more?", "Python?") == "Ada built it."
    assert llm.parse(CFG, "Anything else?", "hi") is None  # only a question: nothing to say, the next key or the static answer
    assert llm.clean("x. " * 200).count("x") <= 160 and llm.clean("Uses three.js daily. " + "word " * 300) == "Uses three.js daily."


def test_prompt_has_no_qualifying_and_keeps_braces_in_the_text_safe():
    msgs = llm.messages(CFG, "en", [{"role": "user", "text": "hi {x}"}, {"role": "assistant", "text": "hello"}], "Python? {y}", "Website", "Ada {braces} Example")
    assert [r for r, _ in msgs] == ["system", "user", "assistant", "user"] and msgs[-1][1] == "Python? {y}" and msgs[1][1] == "hi {x}"
    system = msgs[0][1]
    assert "Ada {braces} Example" in system and "Never ask the visitor anything" in system and CFG.canned["en"].unknown in system
    assert "lead" not in system.lower() and "handoff" not in system.lower() and CFG.canned["en"].contact in system


def env(**kw):
    return SimpleNamespace(**kw)


def gem(text="Ada knows Python."):
    return 200, {}, {"candidates": [{"content": {"parts": [{"thought": True, "text": "hmm"}, {"text": text}]}}]}


def grq(text="Ada knows Python."):
    return 200, {}, {"choices": [{"message": {"content": text}}]}


class Net(list):
    routes: dict = {}


@pytest.fixture
def net(monkeypatch):
    log = Net()
    llm.COOL.clear()

    async def post(url, headers, body):
        log.append((url.split("/")[2], headers.get("x-goog-api-key") or headers.get("authorization"), body, url))
        return log.routes[url.split("/")[2]](len(log))

    monkeypatch.setattr(llm, "post", post)
    return log


async def test_gemini_answer_is_plain_text_with_the_prompt(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: gem()}
    got = await llm.answer(CFG, env(GEMINI_API_KEY="g1"), "en", [{"role": "assistant", "text": "hi"}], "Python?", "Website", CFG.profile["en"])
    assert got == ("Ada knows Python.", CFG.models["gemini"])
    body = net[0][2]
    assert body["contents"][0]["role"] == "model" and body["contents"][-1]["parts"][0]["text"] == "Python?"
    assert "Backend engineer" in body["systemInstruction"]["parts"][0]["text"] and "responseJsonSchema" not in body["generationConfig"]


async def test_query_embedding_is_one_remote_call_with_the_configured_model_and_size(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: (200, {}, {"embedding": {"values": [0.6, 0.8, 0.0]}})}
    assert await llm.embed(CFG, env(GEMINI_API_KEY="g1"), "Python?") == [0.6, 0.8, 0.0]
    assert len(net) == 1 and net[0][3].endswith(f"/{CFG.models['embedding']}:embedContent")
    assert net[0][2] == {"content": {"parts": [{"text": "task: question answering | query: Python?"}]}, "output_dimensionality": 3}


async def test_query_embedding_gives_none_when_every_key_fails_or_the_vector_is_wrong(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: (200, {}, {"embedding": {"values": [1.0, 0.0]}}) if n == 1 else (500, {}, {})}
    assert await llm.embed(CFG, env(GEMINI_API_KEY="a", GEMINI_API_KEY_2="b"), "q") is None
    assert len(net) == 2


async def test_groq_uses_the_numbered_keys_when_gemini_fails(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: (500, {}, {}), "api.groq.com": lambda n: grq()}
    got = await llm.answer(CFG, env(GEMINI_API_KEY="g1", GROQ_API_KEY="base", GROQ_API_KEY_2="extra"), "en", [], "Python?", "Website", "text")
    assert got[1] == CFG.models["groq"] and [k for h, k, b, u in net if h == "api.groq.com"] == ["Bearer extra"]
    assert net[-1][2]["messages"][0]["role"] == "system" and "response_format" not in net[-1][2]


async def test_no_numbered_groq_key_means_no_groq_call(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: (500, {}, {})}
    assert await llm.answer(CFG, env(GEMINI_API_KEY="g1", GROQ_API_KEY="base"), "en", [], "Python?", "Website", "text") is None
    assert {h for h, *_ in net} == {"generativelanguage.googleapis.com"}


async def test_503_earns_one_retry_and_429_cools_the_key(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: (503, {}, {}) if n == 1 else gem()}
    assert await llm.answer(CFG, env(GEMINI_API_KEY="k503"), "en", [], "q", "Website", "t")
    assert [k for h, k, b, u in net] == ["k503", "k503"]
    net.clear()
    net.routes = {"generativelanguage.googleapis.com": lambda n: (429, {"retry-after": "120"}, {})}
    assert await llm.answer(CFG, env(GEMINI_API_KEY="k429"), "en", [], "q", "Website", "t") is None
    assert await llm.answer(CFG, env(GEMINI_API_KEY="k429"), "en", [], "q", "Website", "t") is None
    assert [k for h, k, b, u in net] == ["k429"]  # the second message does not call the cooled key
    assert llm.COOL["k429"] > 0
    net.routes = {"generativelanguage.googleapis.com": lambda n: (429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, {})}
    assert await llm.answer(CFG, env(GEMINI_API_KEY="kdate"), "en", [], "q", "Website", "t") is None
    assert llm.COOL["kdate"] > 0


async def test_an_empty_answer_moves_to_the_next_key(net):
    net.routes = {"generativelanguage.googleapis.com": lambda n: gem("Anything else?") if n == 1 else gem()}
    got = await llm.answer(CFG, env(GEMINI_API_KEY="a", GEMINI_API_KEY_2="b"), "en", [], "q", "Website", "t")
    assert got[0] == "Ada knows Python." and len(net) == 2 and net[0][1] != net[1][1]


async def test_any_failure_of_one_key_moves_to_the_next_key(net):
    def route(n):
        if n == 1:
            raise ValueError("a JsException is none of the usual types")
        return gem()

    net.routes = {"generativelanguage.googleapis.com": route}
    got = await llm.answer(CFG, env(GEMINI_API_KEY="a", GEMINI_API_KEY_2="b"), "en", [], "q", "Website", "t")
    assert got[0] == "Ada knows Python." and len(net) == 2
