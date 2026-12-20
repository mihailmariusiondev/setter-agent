# setter-agent

A Cloudflare **Python Worker** that is the brain of a "talk to my CV" chat. FastAPI serves it, a LangGraph graph runs each turn, Pydantic validates the model's structured output.

For every visitor message it:

1. answers questions about a person **only from a profile text** you give it;
2. qualifies the visitor, **one question per turn** (company, role, remote or not, location, timeline, contact), reading the answers into a `Lead`;
3. when enough is collected, or the visitor asks to talk to the person, ends with a **handoff message** ("X will contact you soon", or a pointer to their email when no contact was collected) and returns the finished lead for you to deliver.

It keeps no state: `POST /chat` takes the message plus the conversation so far and returns the answer plus the new state, so the caller owns storage, rate limits and notifications.

```
POST /chat   {"lang": "en", "message": "...", "history": [{"role": "user", "text": "..."}], "lead": {}, "asked": [], "handed": false}
          -> {"answer": "...", "lead": {...}, "asked": ["company"], "handoff": false, "model": "gemini-...", "ok": true}
```

The graph (`src/graph.py`): `think` (model call) -> `update` (merge the lead, pick the next question or the handoff, compose the answer); a model failure goes to `fallback` (a static answer, nothing asked).
Models (`src/llm.py`): Gemini, then Groq, then a static answer. Optional backup keys per provider: after a 401, 403 or 429 a key rests for a while and the next configured key is used; a 503 gets one retry.

## Run

```sh
uv sync && uv run pytest          # offline: the model and the network are faked
cp src/config.example.json src/config.json   # optional; the example is used without it
printf 'GEMINI_API_KEY=...\n' > .dev.vars     # and GROQ_API_KEY_2 ... for the fallback
uv run pywrangler dev             # http://localhost:8787
```

## Configure

Everything about the person lives in `src/config.json` (gitignored; `src/config.example.json` shows the shape with a fictional profile): the profile text per language, extra prompt rules, the canned replies (unknown, pay, off-topic, handoff, handoff without contact, static), the question for each lead field and their order, and answer guards (regexes that drop a sentence). The file travels in the Worker bundle (`wrangler.jsonc` `rules`), so nothing private is ever committed.

## Deploy

```sh
uv run pywrangler deploy
```

The Worker has no route and no `workers.dev` URL: reach it from another Worker with a service binding (`{"binding": "SETTER", "service": "setter-agent"}`, then `env.SETTER.fetch("https://setter/chat", ...)`). Secrets: `wrangler secret put GEMINI_API_KEY` (numbered extras `_2`, `_3`, ...) and `GROQ_API_KEY_2`, `_3`, ...

Worker limits: 10 ms CPU per request (waiting on `fetch` does not count) and 1 s startup. Python Workers run on Pyodide; LangSmith is not installable there, so tracing is off.

MIT license.
