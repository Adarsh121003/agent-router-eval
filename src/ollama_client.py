"""Thin clients for the local Ollama server: embeddings (with an on-disk cache) and chat."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import requests

from common import CACHE, EMBED_MODEL, EMBED_PREFIX, LLM_MODEL, OLLAMA_URL, SEED

_SESSION = requests.Session()


def embed_live(texts: list[str]) -> np.ndarray:
    """Embed texts with one HTTP call. Returns L2-normalised float32 vectors."""
    r = _SESSION.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [EMBED_PREFIX + t for t in texts], "keep_alive": "60m"},
        timeout=600,
    )
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _key(text: str) -> str:
    return hashlib.sha1((EMBED_MODEL + "|" + EMBED_PREFIX + text).encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Embeddings for training and tuning data, stored in data/cache/ so reruns are fast."""

    def __init__(self, path: Path = CACHE / "embeddings.npz") -> None:
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        if path.exists():
            z = np.load(path, allow_pickle=False)
            for k, v in zip(z["keys"], z["vectors"]):
                self.vectors[str(k)] = v

    def get(self, texts: list[str], batch: int = 64, progress: bool = True) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if _key(t) not in self.vectors))
        if missing:
            from tqdm import tqdm

            it = range(0, len(missing), batch)
            for i in tqdm(it, desc="embedding", disable=not progress):
                chunk = missing[i : i + batch]
                for t, v in zip(chunk, embed_live(chunk)):
                    self.vectors[_key(t)] = v
            self.save()
        return np.stack([self.vectors[_key(t)] for t in texts])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.vectors.keys()))
        vecs = np.stack(list(self.vectors.values()))
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=keys, vectors=vecs)
        tmp.replace(self.path)


def chat(system: str, user: str, num_predict: int = 32) -> dict:
    """One chat call in JSON mode, temperature 0. Returns the raw reply and Ollama's counters."""
    r = _SESSION.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": "json",
            "stream": False,
            "keep_alive": "60m",
            "options": {"temperature": 0, "seed": SEED, "num_predict": num_predict, "num_ctx": 4096},
        },
        timeout=600,
    )
    r.raise_for_status()
    j = r.json()
    return {
        "content": j["message"]["content"],
        "prompt_tokens": j.get("prompt_eval_count"),
        "output_tokens": j.get("eval_count"),
    }
