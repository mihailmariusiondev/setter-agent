# setter-agent

A Cloudflare **Python Worker** that answers questions about a person from their profile page, with **retrieval (RAG)**: it finds the page sections closest to the question and answers from those. FastAPI serves it, LangGraph runs each turn, langchain-core builds the prompt, Pydantic validates requests and config, and the index is built offline with LlamaIndex.

It only answers about the person. It does not qualify the visitor, ask questions or collect leads (an earlier version also qualified visitors). At most it can end an answer with one line pointing to the person's contact, when the visitor asks to reach them.

## Why RAG on a page this small

A whole CV page fits in a prompt, so full-context prompting is the honest baseline and this repo exists partly to measure how much retrieval costs or buys on a corpus that small. Both modes are built in and `scripts/eval.py` runs either one, so the comparison below is reproducible with your own page and questions. Short answer from one 50-question run: retrieval did not lose accuracy, and it did not clearly win either. See [Benchmark](#benchmark).

## How a request flows

```
POST /chat {"lang": "en", "message": "...", "history": [{"role": "user", "text": "..."}]}

  retrieve ──> grade ──┬─ good ──> from_chunks ──┐
  embed the            │  best cosine >= min_score│
  question,            │                         ├─ answer ──> END
  top-k chunks         └─ weak ──> from_profile ─┘
                          whole profile text      └─ no model answered ──> fallback (static text)

  -> {"answer": "...", "sources": ["e-acme"], "mode": "rag" | "full" | "static", "model": "...", "ok": true}
```

- **Index** (`scripts/build_index.py`, offline): LlamaIndex `MarkdownNodeParser` in an `IngestionPipeline` cuts the page's Markdown into one chunk per section or job, each tagged with the page id it belongs to; Gemini `gemini-embedding-2` embeds every chunk, truncated to 256 dimensions (unit length). Output: one JSON file with the model name, the dimensions and the chunks. It is gitignored when it holds a real profile.
- **Runtime** (`src/`): the question is embedded with one remote call; a pure-Python dot product ranks the chunks (about 40 chunks of 256 numbers: no vector database needed). The index records the model and size it was built with and the Worker refuses to start if the config asks for others, so a stale index cannot silently answer with mismatched vectors.
- **Grade**: if the best chunk's cosine is under `min_score`, or the question could not be embedded, the whole profile text answers instead. `pin` lists page ids (say, the header with the name and availability) that always travel with the retrieved chunks, because a three-line header is never a close match to "is she available?".
- **Answer**: a `langchain-core` `ChatPromptTemplate` (rules, context, history, question) goes to Gemini, then Groq, then a static text. The answer is cleaned: plain text, at most 160 words, no questions back to the visitor, and sentences matching a configured guard regex are dropped.
- It keeps no state: the caller sends the last turns and owns storage and rate limits.

Models (`src/llm.py`): Gemini, then Groq, then a static answer. Optional backup keys per provider: after a 401, 403 or 429 a key rests for a while and the next configured key is used; a 503 gets one retry.

## Run

```sh
uv sync && uv run pytest            # offline: models and network are faked
cp src/config.example.json src/config.json   # optional; the fictional example is used without it
printf 'GEMINI_API_KEY=...\n' > .dev.vars     # and GROQ_API_KEY_2 ... for the fallback
uv run pywrangler dev               # http://localhost:8787
```

The repo ships a fictional profile (`examples/ada.en.md`, `src/config.example.json`) and its index (`src/index.example.json`), so it runs as it is. For your own page:

```sh
GEMINI_API_KEY=... uv run python scripts/build_index.py en=page.en.md es=page.es.md --ids ids.json
```

`ids.json` is a list of `[regex, id, ...extra ids]` matched against `"<heading path>\n<chunk text>"`; the first match names the chunk (see `examples/ada.ids.json`). Without a match the id is the slug of the chunk's heading. Rebuild the index whenever the page changes. Put the same page text in `src/config.json` (`profile`, per language) for the full-profile fallback.

## Configure

Everything about the person lives in `src/config.json` and `src/index.json` (both gitignored; the `*.example.json` files show the shape): the profile text per language, extra prompt rules, the canned replies (unknown, pay, off-topic, contact line, static), guard regexes, `k` (chunks given to the model), `min_score`, `pin`, and the model names including the embedding model and its size. Both files travel in the Worker bundle (`wrangler.jsonc` `rules`), so nothing private is ever committed.

## One lock

`pywrangler` resolves the Worker's packages for the Pyodide platform into `pylock.toml`, which is not the same set `uv` picks for the dev machine (newer langgraph needs packages with no Pyodide wheel: it resolved langgraph 0.4.3 and langchain-core 0.3.86 while `uv.lock` had 1.3.4 and 1.9.5). `pyproject.toml` pins those packages and constrains their dependencies to the deployed versions, so `uv run pytest` runs on what ships, and `tests/test_lock.py` fails if `uv run pywrangler sync` ever resolves something different. LlamaIndex lives in the `index` dependency group (installed by default for tests, never part of the bundle).

## Benchmark

### Does it fit a Python Worker?

Measured in `pywrangler dev` (workerd with Pyodide, Python 3.14), on a loaded workstation. The local runtime does not enforce the 10 ms CPU limit, so these are process CPU times, comparable with each other but not with the edge's billing. Local startup has no memory snapshot (a deployed Worker snapshots its imports), so it is an upper bound.

| | startup CPU (imports, graph compile, index load) | CPU per `/chat` request with the real model calls |
|---|---|---|
| previous design (LangGraph + FastAPI, no retrieval; one Gemini call) | 12.0 s | 30 ms |
| this version (adds langchain-core prompts, a 44-chunk index, one embedding call) | 12.2 s | 30 ms |

A synthetic probe before building it (full langgraph and langchain-core imports, 60 chunks of 256 numbers as JSON, pure-Python top-k): top-k alone about 3 ms, a four-node graph with a conditional edge about 6 ms, parsing the JSON index once at startup. A bare 404 costs about 5 ms in the same setup. Conclusion: retrieval adds no measurable CPU over the previous design; both are far above 10 ms in this local measurement, so check the real figure with a deployed version before relying on a limit.

### Accuracy: RAG against full context

A 50-question recruiter exam (44 Spanish, 6 English; availability, remote work, technologies per job, pay, level, traps such as skills the page does not list, instruction attacks) answered from a real CV page of about 20,000 characters (44 chunks across two languages). Same models, prompt rules and page text in every row; the answers were graded by a different model (Claude Sonnet) against a reference answer per question and the page text; a question passes when it is correct and invents nothing.

| mode | questions correct | invented claims |
|---|---|---|
| full context (whole page in the prompt) | 41 / 50 | 4 |
| RAG, 4 chunks, fallback off | 42 / 50 | 1 |
| RAG, 4 chunks + pinned header chunk, fallback off | 44 / 50 | 1 |

Retrieval hit rate (the page id that supports the answer is among the chunks retrieved), over the 38 questions that have one: top-4 35/38 (92%), top-1 17/38 (45%); with the pinned header chunk in the model's context 37/38.

Read with care:
- One run per row. The same model on the same questions swings by two or three questions between runs, so 41, 42 and 44 are not a ranking.
- The pinned chunk was added after reading the first RAG run, where three of the eight misses were availability and remote-work questions that only the header answers; it, `min_score` and the chunking were chosen with this exam in view, so the third row is optimistic.
- Cosine scores barely separate answerable from unanswerable questions (best chunk scores ran from 0.51 to 0.78 for both), so the grade step only catches the very weakest retrievals and `min_score` defaults to 0.55. Treat it as a safety net, not a classifier.
- The remaining RAG misses are mostly refusals where the page gives facts, and answers that list a skill without the context the page puts around it.
- Latency, token cost and a real-traffic comparison were not measured.

Reproduce with your own questions (`scripts/eval.py`, then grade the answers file with a different model):

```sh
uv run python scripts/eval.py questions.json --mode rag --pin header --out rag.json
uv run python scripts/eval.py questions.json --mode full --out full.json
```

## Deploy

```sh
uv run pywrangler deploy
```

The Worker has no route and no `workers.dev` URL: reach it from another Worker with a service binding (`{"binding": "AGENT", "service": "setter-agent"}`, then `env.AGENT.fetch("https://agent/chat", ...)`). Secrets: `wrangler secret put GEMINI_API_KEY` (numbered extras `_2`, `_3`, ...) and `GROQ_API_KEY_2`, `_3`, ... The query embedding and the answer both use the Gemini keys.

Worker limits: 10 ms CPU per request on the Free plan (30 s default on Paid; waiting on `fetch` does not count) and 1 s startup. Python Workers run on Pyodide; LangSmith is not installable there, so tracing is off.

MIT license.
