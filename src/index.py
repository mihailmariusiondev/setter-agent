"""The retrieval index built offline by scripts/build_index.py: chunks of the profile with their vectors. Plain JSON and a pure-Python dot product:
60 chunks of 256 numbers are far under the Worker's CPU budget, so there is no vector database."""
import json
from pathlib import Path

from config import Config


class Index:
    def __init__(self, data: dict):
        self.model, self.dims, self.chunks = data["model"], data["dims"], data["chunks"]

    def check(self, cfg: Config) -> "Index":
        """Queries must be embedded the way the chunks were: same model, same size. Fails at startup, never silently at the first question."""
        if (self.model, self.dims) != (cfg.models["embedding"], cfg.dims) or any(len(c["v"]) != self.dims for c in self.chunks):
            raise ValueError(f"index was built with {self.model}/{self.dims}, config asks for {cfg.models['embedding']}/{cfg.dims}: rebuild it")
        return self

    def search(self, lang: str, q: list[float], k: int) -> list[dict]:
        """The k chunks of this language closest to q (vectors are unit length, so a dot product is the cosine), best first, each with its score."""
        scored = [{**c, "score": sum(a * b for a, b in zip(q, c["v"]))} for c in self.chunks if c["lang"] == lang]
        return sorted(scored, key=lambda c: -c["score"])[:k]


def load(path: Path, cfg: Config) -> Index:
    return Index(json.loads(path.read_text())).check(cfg)
