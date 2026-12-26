"""Answer a question set with the real graph and models, in one of two modes, and score the retrieval.

  uv run python scripts/eval.py questions.json --mode rag|full [--out answers.json] [--dev-vars .dev.vars] [--pin top] [--only q01,q02]

questions.json: a list of {"id", "lang", "q", "proof": [page ids that support the answer]} (extra fields are ignored).
  rag   retrieval always answers (min_score = -2): the fallback is off, so the numbers are the RAG pipeline alone.
  full  the whole profile always answers (min_score = 2): the full-context baseline, same prompt, models and text.
The output is {"answers": {id: {"text", "model", "mode", "sources", "top_score", "ranked"}}} plus the retrieval hit rate on stdout: a question counts when a
chunk carrying one of its proof ids is in the top k (top 1 also shown). Questions whose proof ids are not in the index (refusals have none) are left out.
Grading the answers is a separate step (a different model, with a reference answer per question)."""
import argparse
import asyncio
import json
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import config  # noqa: E402
import graph  # noqa: E402
import index  # noqa: E402
import llm  # noqa: E402


async def post(url, headers, body):
    """llm.post for a normal Python process (the Worker's own fetch only exists inside Pyodide)."""
    def go():
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                data = json.loads(e.read() or b"{}")
            except ValueError:
                data = {}
            return e.code, {k.lower(): v for k, v in e.headers.items()}, data
        except Exception:
            return 599, {}, {}

    return await asyncio.to_thread(go)


async def main(a):
    llm.post = post
    env = types.SimpleNamespace(**dict((k.strip(), v.strip().strip("\"'")) for k, v in (l.split("=", 1) for l in Path(a.dev_vars).read_text().splitlines() if "=" in l)))
    cfg = config.load().model_copy(update={"min_score": -2.0 if a.mode == "rag" else 2.0, **({"pin": a.pin.split(",")} if a.pin else {})})
    idx = index.load(config.index_path(), cfg)
    compiled = graph.build(cfg, idx, llm.embed, llm.answer)
    qs = [q for q in json.loads(Path(a.questions).read_text()) if not a.only or q["id"] in a.only.split(",")]
    answers, hits = {}, {"k": [], "1": [], "ctx": []}
    known = {i for c in idx.chunks for i in (c["id"], *c.get("also", []))}
    for q in qs:
        for _ in range(3):  # a free key can be rate limited or in a 503 storm: ask again after a pause
            r = await graph.run(compiled, env, q["lang"], q["q"], [])
            if r["ok"] and (a.mode == "full" or r["mode"] == "rag"):  # a failed embedding answers from the whole profile
                break
            await asyncio.sleep(8)
        else:
            print(f"\n{q['id']}: no {a.mode} answer, its row holds a {r['mode']} one")
        ranked = [{"id": h["id"], "score": round(h["score"], 3)} for h in r["hits"]]
        answers[q["id"]] = {"text": r["answer"], "model": r["model"], "mode": r["mode"], "sources": r["sources"], "top_score": ranked[0]["score"] if ranked else None, "ranked": ranked}
        want = set(q.get("proof", [])) & known
        if want:
            carried = [{h["id"], *h.get("also", [])} for h in r["hits"]]
            hits["k"].append(any(want & ids for ids in carried))
            hits["1"].append(bool(carried) and bool(want & carried[0]))
            hits["ctx"].append(any(want & {c["id"], *c.get("also", [])} for c in r["context"]) if r["mode"] == "rag" else False)
        print(".", end="", flush=True)
        await asyncio.sleep(2)
    Path(a.out).write_text(json.dumps({"target": a.mode, "model": cfg.models["gemini"], "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "answers": answers}, ensure_ascii=False, indent=1))
    n = len(hits["k"])
    print(f"\n{len(qs)} answers -> {a.out}; retrieval hit rate over {n} questions with a proof id in the index: top-{cfg.k} {sum(hits['k'])}/{n}, top-1 {sum(hits['1'])}/{n}, in the model's context (pinned + retrieved) {sum(hits['ctx'])}/{n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--mode", choices=["rag", "full"], required=True)
    ap.add_argument("--out", default="answers.json")
    ap.add_argument("--dev-vars", default=str(Path(__file__).parent.parent / ".dev.vars"))
    ap.add_argument("--only")
    ap.add_argument("--pin", help="comma-separated page ids always sent with the retrieved chunks (default: the config's pin)")
    asyncio.run(main(ap.parse_args()))
