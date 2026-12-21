"""Worker entry point. Docs: https://developers.cloudflare.com/workers/languages/python/packages/fastapi/ (asgi.entrypoint)."""
from workers import asgi

import config
import index
import llm
from app import create_app

cfg = config.load()
Default = asgi.entrypoint(create_app(cfg, index.load(config.index_path(), cfg), llm.embed, llm.answer))
