import json
import os
from pathlib import Path

from kreda.rl.io import digest


def _legacy_text(name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("invalid template name")
    directory = Path(os.environ.get("WADE_PROMPT_DIR", Path.home() / ".wade" / "private"))
    path = (directory / (name + ".txt")).resolve()
    repo = Path(__file__).resolve().parents[3]
    if (repo / ".git").exists() and path.is_relative_to(repo):
        raise ValueError("set WADE_PROMPT_DIR outside the repository")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("empty private template")
    return text


def material_text(directory):
    directory = Path(directory)
    manifest = directory / "manifest.json"
    binding = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    if "private_template" in binding:
        text = _legacy_text(binding["private_template"])
    else:
        text = (directory / "system_prompt.txt").read_text(encoding="utf-8")
    if ("private_template" in binding or "rubric_version" in binding) and digest(text) != binding["prompt_sha256"]:
        raise ValueError("prompt changed since material preparation")
    return text
