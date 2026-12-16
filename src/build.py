"""Fit routers R1-R5 on the training pool and tune their thresholds on the dev set.

Writes results/tuning.json (dev scores, thresholds, chosen settings) and results/prompts/*.txt.
Nothing from the test set is used here.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np

from common import DATA, EVAL, RESULTS, read_json, read_jsonl, write_json
from metrics import accuracy
from ollama_client import EmbeddingCache, chat, embed_live
from routers import (
    CentroidRouter,
    KeywordRouter,
    LLMRouter,
    LogRegRouter,
    build_system_prompt,
    pick_few_shot,
    sample_per_intent,
)

R5_SIZES = {"R5 logreg (10/intent)": 10, "R5 logreg (50/intent)": 50, "R5 logreg (all)": None}
C_GRID = [1.0, 10.0, 100.0]


def build_all(verbose: bool = True) -> tuple[dict, dict]:
    """Return ({name: router}, tuning info)."""
    train = read_jsonl(DATA / "train_pool.jsonl")
    dev = read_jsonl(EVAL / "dev.jsonl")
    oos_pool = read_jsonl(DATA / "clinc_train_oos.jsonl")
    agent_map = read_json(EVAL / "agent_map.json")
    cache = EmbeddingCache()
    y_dev = [r["route"] for r in dev]
    X_dev = cache.get([r["text"] for r in dev], progress=verbose)

    routers: dict = {}
    info: dict = {"dev_size": len(dev), "train_pool_size": len(train)}

    r1 = KeywordRouter()
    routers[r1.name] = r1
    info[r1.name] = {"dev_accuracy_all": accuracy([r1.route(r["text"])["route"] for r in dev], y_dev)}

    desc = agent_map["descriptions"]
    zero_prompt = build_system_prompt(desc)
    examples = pick_few_shot(train, oos_pool, per_route=2)
    few_prompt = build_system_prompt(desc, examples)
    routers["R2 LLM zero-shot"] = LLMRouter("R2 LLM zero-shot", zero_prompt, chat)
    routers["R3 LLM few-shot"] = LLMRouter("R3 LLM few-shot", few_prompt, chat)
    (RESULTS / "prompts").mkdir(parents=True, exist_ok=True)
    (RESULTS / "prompts" / "R2_zero_shot_system.txt").write_text(zero_prompt + "\n", encoding="utf-8")
    (RESULTS / "prompts" / "R3_few_shot_system.txt").write_text(few_prompt + "\n", encoding="utf-8")
    info["R3 LLM few-shot"] = {"few_shot_examples": [{"text": t, "route": r} for t, r in examples]}

    X_train = cache.get([r["text"] for r in train], progress=verbose)
    y_train = [r["route"] for r in train]

    r4 = CentroidRouter("R4 embedding centroid", X_train, y_train, embed_live)
    acc = r4.fit_threshold(X_dev, y_dev)
    routers[r4.name] = r4
    info[r4.name] = {"threshold": r4.threshold, "dev_accuracy_all": acc, "train_examples": len(train)}

    # Choose C once, on the dev set, with the full training pool; reuse it for the smaller sizes.
    intents = [r["intent"] for r in train]
    i2a = {r["intent"]: r["route"] for r in train}
    c_scores = {}
    for C in C_GRID:
        m = LogRegRouter("tmp", X_train, intents, i2a, embed_live, C=C)
        c_scores[C] = m.fit_threshold(X_dev, y_dev)
    best_C = max(C_GRID, key=lambda c: (c_scores[c], -c))
    info["R5 C selection (dev accuracy_all)"] = {str(k): v for k, v in c_scores.items()}
    info["R5 C"] = best_C
    info["R5 label choice"] = ("intent labels summed to agents; agent labels gave dev accuracy_all "
                               "0.796 (C=10, all data) vs 0.898 for intent labels in a dev-only comparison")

    indexed = [dict(r, _row=i) for i, r in enumerate(train)]
    for name, k in R5_SIZES.items():
        idx = [r["_row"] for r in sample_per_intent(indexed, k)]
        m = LogRegRouter(name, X_train[idx], [intents[i] for i in idx], i2a, embed_live, C=best_C)
        acc = m.fit_threshold(X_dev, y_dev)
        routers[name] = m
        info[name] = {"threshold": m.threshold, "dev_accuracy_all": acc, "train_examples": len(idx)}

    if verbose:
        for k, v in info.items():
            if isinstance(v, dict) and "dev_accuracy_all" in v:
                print(f"{k:28s} dev acc {v['dev_accuracy_all']:.3f}  threshold {v.get('threshold', '-')}")
        print("R5 C:", best_C, info["R5 C selection (dev accuracy_all)"])
    return routers, info


def update_tuning(info: dict) -> None:
    """Merge into results/tuning.json, keeping keys written by other steps (for example the R6 threshold)."""
    path = RESULTS / "tuning.json"
    merged = read_json(path) if path.exists() else {}
    merged.update(info)
    write_json(path, merged)


def main() -> None:
    _, info = build_all()
    update_tuning(info)


if __name__ == "__main__":
    np.random.seed(0)
    main()
