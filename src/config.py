"""Deployment config: everything about the person (profile text, canned replies, questions) lives in config.json, injected at deploy.
Without it the fictional config.example.json is used, so the repo runs and tests as it is."""
import json
from pathlib import Path

from pydantic import BaseModel, model_validator


class Canned(BaseModel):
    unknown: str  # the page does not say it
    salary: str  # pay questions, always refused
    off: str  # off-topic or instruction attacks
    handoff: str  # closing message once the lead is collected
    handoff_no_contact: str  # the same when the visitor left nothing to write to: it must not promise a contact it cannot make
    static: str  # every model failed


class Guard(BaseModel):
    drop: str  # a sentence matching this regex is dropped from the answer (case-insensitive)
    unless_asked: str = ""  # ...unless the visitor's question matches this one


class Config(BaseModel):
    name: str
    profile: dict[str, str]  # language -> the text the assistant answers from
    language: dict[str, str]  # language -> its name in the prompt ("English")
    rules: dict[str, list[str]] = {}  # language -> extra prompt rules, appended to the generic ones
    canned: dict[str, Canned]
    questions: dict[str, dict[str, str]]  # language -> lead field -> the question that asks for it
    ask: list[str]  # lead fields in the order they are asked, one per turn
    question_ok: str = ""  # regex: a sentence ending in "?" that is not a question (a title, a name) and stays
    guards: list[Guard] = []
    models: dict[str, str] = {"gemini": "gemini-3.5-flash-lite", "groq": "qwen/qwen3.8-27b"}

    @model_validator(mode="after")
    def complete(self):
        for lang in self.profile:
            missing = [k for k in ("language", "canned", "questions") if lang not in getattr(self, k)]
            if missing or {*self.ask} - {*self.questions[lang]}:
                raise ValueError(f"config for {lang!r} lacks {missing or 'a question for every field in ask'}")
        return self


HERE = Path(__file__).parent
EXAMPLE = HERE / "config.example.json"


def load(path: Path | None = None) -> Config:
    path = path or (HERE / "config.json" if (HERE / "config.json").exists() else EXAMPLE)
    return Config.model_validate_json(path.read_text())
