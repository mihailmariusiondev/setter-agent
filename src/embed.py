"""Embedding text formats and request shape, shared by the Worker (query) and the offline index build (documents).
Source: https://ai.google.dev/gemini-api/docs/embeddings (gemini-embedding-2: the task goes in the text, `output_dimensionality` truncates and
the model re-normalizes, so a dot product of two vectors is their cosine)."""
import math

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"


def query_text(q: str) -> str:
    return f"task: question answering | query: {q}"


def document_text(path: str, text: str) -> str:
    return f"title: {path or 'none'} | text: {text}"


def body(text: str, dims: int) -> dict:
    return {"content": {"parts": [{"text": text}]}, "output_dimensionality": dims}


def vector(data: dict, dims: int) -> list[float]:
    """The embedding of an embedContent response; refuses a wrong size or a vector that is not unit length."""
    v = data["embedding"]["values"]
    if len(v) != dims or abs(math.sqrt(sum(x * x for x in v)) - 1) > 0.01:
        raise ValueError(f"unexpected embedding: {len(v)} values")
    return v
