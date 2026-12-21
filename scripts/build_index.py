"""Build the retrieval index offline: split each profile page (Markdown) into one chunk per section or job with LlamaIndex, tag every chunk with the
page id it belongs to, embed it with Gemini and write one JSON file for the Worker (src/index.json, gitignored: it holds the real profile text).

  GEMINI_API_KEY=... uv run python scripts/build_index.py en=page.md [es=pagina.md ...] [--ids ids.json] [--out src/index.json] [--model gemini-embedding-2] [--dims 256]

ids.json is a list of [regex, id, *also]: the first regex that matches "<path of headings>\\n<chunk text>" (re.MULTILINE) gives the chunk its id (and optional
extra ids, e.g. the section a job belongs to); without a match the id is the slug of the chunk's own heading. The id is what an answer reports as its source
and what the eval counts as a retrieval hit.
Sources: https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/ (MarkdownNodeParser),
https://developers.llamaindex.ai/python/framework/module_guides/loading/ingestion_pipeline/ (IngestionPipeline), https://ai.google.dev/gemini-api/docs/embeddings."""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import embed as emb  # noqa: E402

MIN_CHARS = 40  # a node that is only its heading ("## Experience", whose jobs are separate nodes) carries nothing to retrieve


def chunks(lang: str, markdown: str, rules: list[list[str]]) -> list[dict]:
    nodes = IngestionPipeline(transformations=[MarkdownNodeParser()]).run(documents=[Document(text=markdown)])
    out = []
    for n in nodes:
        text, path = n.text.strip(), n.metadata.get("header_path", "/")
        if len(text) < MIN_CHARS:
            continue
        slug = re.sub(r"\W+", "-", text.splitlines()[0].lstrip("# ").lower()).strip("-")
        id, *also = next((r[1:] for r in rules if re.search(r[0], f"{path}\n{text}", re.M)), [slug])
        out.append({"id": id, **({"also": also} if also else {}), "lang": lang, "path": path.strip("/").replace("/", " > "), "text": text})
    return out


def gemini_embed(model: str, dims: int, key: str):
    def go(text: str) -> list[float]:
        req = urllib.request.Request(emb.URL.format(model=model), data=json.dumps(emb.body(text, dims)).encode(), method="POST", headers={"content-type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=60) as r:
            return emb.vector(json.load(r), dims)

    return go


def build(pages: dict[str, str], rules: list[list[str]], embed_one, model: str, dims: int) -> dict:
    cs = [c for lang, md in pages.items() for c in chunks(lang, md, rules)]
    for c in cs:
        c["v"] = [round(x, 5) for x in embed_one(emb.document_text(c["path"], c["text"]))]
    return {"model": model, "dims": dims, "chunks": cs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="+", help="lang=path.md")
    ap.add_argument("--ids")
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "src" / "index.json"))
    ap.add_argument("--model", default="gemini-embedding-2")
    ap.add_argument("--dims", type=int, default=256)
    a = ap.parse_args()
    pages = {p.split("=", 1)[0]: Path(p.split("=", 1)[1]).read_text() for p in a.pages}
    data = build(pages, json.loads(Path(a.ids).read_text()) if a.ids else [], gemini_embed(a.model, a.dims, os.environ["GEMINI_API_KEY"]), a.model, a.dims)
    Path(a.out).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{len(data['chunks'])} chunks, {a.model}/{a.dims} -> {a.out}")
    for c in data["chunks"]:
        print(f"  {c['lang']} {c['id']:<16} {len(c['text']):>5} chars  {c['path']}")
