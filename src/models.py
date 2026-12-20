"""Pydantic models: what the model must return (structured output) and what the lead holds."""
import re
from typing import Literal

from pydantic import BaseModel, field_validator


class Lead(BaseModel):
    """Only what the visitor said about themselves and their offer in the conversation."""

    company: str = ""
    role: str = ""
    work_mode: Literal["", "remote", "hybrid", "onsite"] = ""
    location: str = ""  # office city and days
    salary: str = ""  # the visitor's own words
    contract: str = ""
    employer_type: Literal["", "direct", "agency"] = ""
    contact: str = ""  # an email, a LinkedIn URL or a phone number they gave
    timeline: str = ""  # when they want someone to start

    @field_validator("*", mode="before")
    @classmethod
    def tidy(cls, v):  # model text is untrusted: strings only, one line, capped
        return re.sub(r"\s+", " ", v).strip()[:160] if isinstance(v, str) else ""


class Reply(BaseModel):
    answer: str
    lead: Lead
    wants_handoff: bool  # the visitor asked to talk to, call or be contacted by the person


def strict(s: dict, defs: dict | None = None) -> dict:
    """JSON Schema in the shape strict structured output wants (Gemini responseJsonSchema, Groq strict): refs inlined,
    every property required, no extra properties, no titles or defaults."""
    defs = s.get("$defs", {}) if defs is None else defs
    if "$ref" in s:
        return strict(defs[s["$ref"].rsplit("/", 1)[-1]], defs)
    s = {k: v for k, v in s.items() if k not in ("title", "default", "description", "$defs")}
    if s.get("type") == "object":
        s |= {"additionalProperties": False, "required": [*s["properties"]], "properties": {k: strict(v, defs) for k, v in s["properties"].items()}}
    return s


SCHEMA = strict(Reply.model_json_schema())
