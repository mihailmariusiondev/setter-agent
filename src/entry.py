"""Worker entry point. Docs: https://developers.cloudflare.com/workers/languages/python/packages/fastapi/ (asgi.entrypoint)."""
from workers import asgi

import config
import llm
from app import create_app

Default = asgi.entrypoint(create_app(config.load(), llm.answer))
