"""One lock: the versions the tests run on are the versions pywrangler deploys (pylock.toml, written by `uv run pywrangler sync`; gitignored, so skipped on a fresh clone)."""
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

PYLOCK = Path(__file__).parent.parent / "pylock.toml"


@pytest.mark.skipif(not PYLOCK.exists(), reason="run `uv run pywrangler sync` first")
def test_installed_versions_equal_the_deployed_ones():
    deployed = {p["name"]: p["version"] for p in tomllib.loads(PYLOCK.read_text())["packages"]}
    installed = {}
    for name, version in deployed.items():
        try:
            installed[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass  # msgpack and friends only exist in the bundle when something imports them
    assert {"langgraph", "langchain-core", "pydantic", "fastapi"} <= installed.keys()
    assert {n: (deployed[n], v) for n, v in installed.items() if v != deployed[n]} == {}
