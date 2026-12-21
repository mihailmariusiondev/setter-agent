"""Deployment config: everything about the person (profile text, canned replies) lives in config.json, injected at deploy.
Without it the fictional config.example.json is used, so the repo runs and tests as it is."""
import json
from pathlib import Path

from pydantic import BaseModel, model_validator


class Canned(BaseModel):
    unknown: str  # the page does not say it
    salary: str  # pay questions, always refused
    off: str  # off-topic or instruction attacks
    static: str  # every model failed
    contact: str = ""  # the one closing line pointing to the person's contact, used only when the visitor asks to talk to them


class Guard(BaseModel):
    drop: str  # a sentence matching this regex is dropped from the answer (case-insensitive)
    unless_asked: str = ""  # ...unless the visitor's question matches this one


class Config(BaseModel):
    name: str
    profile: dict[str, str]  # language -> the whole profile text: the fallback context and the source of the index
    language: dict[str, str]  # language -> its name in the prompt ("English")
    rules: dict[str, list[str]] = {}  # language -> extra prompt rules, appended to the generic ones
    canned: dict[str, Canned]
    question_ok: str = ""  # regex: a sentence ending in "?" that is not a question (a title, a name) and stays
    guards: list[Guard] = []
    models: dict[str, str] = {"gemini": "gemini-3.5-flash-lite", "groq": "qwen/qwen3.8-27b", "embedding": "gemini-embedding-2"}
    dims: int = 256  # embedding size: must equal the index's, checked when the index loads
    k: int = 4  # chunks given to the model
    pin: list[str] = []  # page ids whose chunks always go to the model with the retrieved ones (the header: name, availability), too short to ever be a close match
    min_score: float = 0.55  # cosine of the best chunk under which retrieval is "weak" and the whole profile is used instead

    @model_validator(mode="after")
    def complete(self):
        for lang in self.profile:
            missing = [k for k in ("language", "canned") if lang not in getattr(self, k)]
            if missing:
                raise ValueError(f"config for {lang!r} lacks {missing}")
        return self


HERE = Path(__file__).parent
EXAMPLE = HERE / "config.example.json"
INDEX_EXAMPLE = HERE / "index.example.json"


def load(path: Path | None = None) -> Config:
    path = path or (HERE / "config.json" if (HERE / "config.json").exists() else EXAMPLE)
    return Config.model_validate_json(path.read_text())


def index_path() -> Path:
    """The deployment's own index (gitignored) when present, else the fictional one that matches config.example.json."""
    return HERE / "index.json" if (HERE / "index.json").exists() else INDEX_EXAMPLE
