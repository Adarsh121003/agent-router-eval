"""Shared paths, constants, JSONL helpers and environment logging."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
EVAL = ROOT / "eval"
RESULTS = ROOT / "results"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"
# nomic-embed-text expects a task prefix; "classification: " is the one meant for this use.
EMBED_PREFIX = "classification: "
SEED = 42

AGENTS = ["cards", "payments", "topup_cash", "account", "fees_fx"]
NONE = "none"
ROUTES = AGENTS + [NONE]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _ollama_models() -> dict:
    import requests

    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()["models"]
        return {m["name"]: m["digest"][:12] for m in tags if m["name"] in (LLM_MODEL, EMBED_MODEL + ":latest")}
    except Exception as exc:  # pragma: no cover - logging only
        return {"error": exc.__class__.__name__}


def _ollama_version() -> str:
    import requests

    try:
        return requests.get(f"{OLLAMA_URL}/api/version", timeout=10).json()["version"]
    except Exception as exc:  # pragma: no cover
        return f"unavailable ({exc.__class__.__name__})"


def environment() -> dict:
    """Hardware and software versions. No user names or home paths."""
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                ram_gb = round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    pkgs = ["langgraph", "langchain-core", "scikit-learn", "numpy", "pandas", "scipy", "requests"]
    gpu = "none used (CPU only)"
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10).stdout
        if "GPU" in out:
            gpu = "see ollama ps"
    except Exception:
        pass
    return {
        "cpu": cpu,
        "cpu_threads": __import__("os").cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": {p: metadata.version(p) for p in pkgs},
        "ollama": _ollama_version(),
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL,
        "model_digests": _ollama_models(),
        "seed": SEED,
    }
