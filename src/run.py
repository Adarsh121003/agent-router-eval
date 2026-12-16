"""Run routers on the test set (or dev set) and log every routing decision with its latency.

  python -I src/run.py fast        R1, R4, R5 (x3) on the test set; router order shuffled per request
  python -I src/run.py llm         R2 and R3 on the test set; resumable
  python -I src/run.py llm-dev     R3 on the dev set (needed to tune the R6 cascade); resumable
  python -I src/run.py timing      latency only: every router on the same 200 test requests, on a quiet
                                   machine (refuses to start when the 1-minute load average is above 1.5)

Timing: single thread, one request at a time, wall-clock around router.route(text), which includes
the HTTP call to the local Ollama server (embedding or chat). 20 dev requests warm up each router first.
LLM routers run in separate passes (pass order shuffled with the seed) instead of interleaved per
request: interleaving two different system prompts would defeat Ollama's prompt-prefix cache, which
a real deployment with one fixed router prompt would always benefit from.

Each row also stores the 1-minute load average, so runs disturbed by other work on the machine can be spotted.
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

from tqdm import tqdm

from build import build_all, update_tuning
from common import DATA, EVAL, RESULTS, SEED, append_jsonl, environment, read_json, read_jsonl, write_json, write_jsonl

RUNS = DATA / "runs"
FAST = ["R1 keywords", "R4 embedding centroid", "R5 logreg (10/intent)", "R5 logreg (50/intent)", "R5 logreg (all)"]
LLM = ["R2 LLM zero-shot", "R3 LLM few-shot"]
N_WARMUP = 20
N_TIMING = 200
MAX_LOAD_FOR_TIMING = 1.5


def slug(name: str) -> str:
    return name.split()[0]


def timed_route(router, text: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    out = router.route(text)
    return out, time.perf_counter() - t0


def warm_up(routers: list, dev: list[dict]) -> None:
    for r in routers:
        for row in dev[:N_WARMUP]:
            r.route(row["text"])


def run_fast(routers: dict, items: list[dict], dev: list[dict]) -> None:
    rng = random.Random(SEED)
    chosen = [routers[n] for n in FAST]
    warm_up(chosen, dev)
    rows = []
    for item in tqdm(items, desc="fast routers"):
        order = chosen[:]
        rng.shuffle(order)
        for r in order:
            out, dt = timed_route(r, item["text"])
            rows.append({"id": item["id"], "router": r.name, "route": out["route"], "score": out.get("score"),
                         "latency_s": dt, "llm_calls": 0, "load1": os.getloadavg()[0]})
    write_jsonl(RUNS / "fast_test.jsonl", rows)


def run_llm(routers: dict, names: list[str], items: list[dict], dev: list[dict], split: str) -> None:
    rng = random.Random(SEED)
    order = names[:]
    rng.shuffle(order)
    for name in order:
        r = routers[name]
        path = RUNS / f"{slug(name)}_{split}.jsonl"
        done = {row["id"] for row in read_jsonl(path)}
        todo = [it for it in items if it["id"] not in done]
        if not todo:
            continue
        warm_up([r], dev)
        for item in tqdm(todo, desc=f"{name} on {split}"):
            out, dt = timed_route(r, item["text"])
            append_jsonl(path, {"id": item["id"], "router": name, "route": out["route"], "valid": out["valid"],
                                "error": out["error"], "raw": out["raw"], "prompt_tokens": out["prompt_tokens"],
                                "output_tokens": out["output_tokens"], "latency_s": dt, "llm_calls": 1,
                                "load1": os.getloadavg()[0]})


def run_timing(routers: dict, items: list[dict], dev: list[dict]) -> None:
    """Latency pass on a quiet machine. Fast routers interleaved in shuffled order per request;
    LLM routers in separate passes (see module docstring). Same requests for every router."""
    # Fitting the routers just above raises the load average by itself, so wait for it to settle.
    deadline = time.time() + 600
    while os.getloadavg()[0] > MAX_LOAD_FOR_TIMING and time.time() < deadline:
        time.sleep(10)
    load = os.getloadavg()[0]
    if load > MAX_LOAD_FOR_TIMING and "--force" not in sys.argv:
        raise SystemExit(f"load average {load:.1f} > {MAX_LOAD_FOR_TIMING}: machine is busy, timing skipped")
    print(f"timing starts at load average {load:.2f}")
    rng = random.Random(SEED)
    sample = rng.sample(items, N_TIMING)
    path = RUNS / "timing_test.jsonl"
    rows = []
    fast = [routers[n] for n in FAST]
    warm_up(fast, dev)
    for item in tqdm(sample, desc="timing fast routers"):
        order = fast[:]
        rng.shuffle(order)
        for r in order:
            out, dt = timed_route(r, item["text"])
            rows.append({"id": item["id"], "router": r.name, "route": out["route"], "score": out.get("score"),
                         "latency_s": dt, "load1": os.getloadavg()[0]})
    llm = LLM[:]
    rng.shuffle(llm)
    for name in llm:
        r = routers[name]
        warm_up([r], dev)
        for item in tqdm(sample, desc=f"timing {name}"):
            out, dt = timed_route(r, item["text"])
            rows.append({"id": item["id"], "router": name, "route": out["route"], "latency_s": dt,
                         "load1": os.getloadavg()[0]})
    write_jsonl(path, rows)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
    test = read_jsonl(EVAL / "test.jsonl")
    dev = read_jsonl(EVAL / "dev.jsonl")
    routers, info = build_all(verbose=False)
    update_tuning(info)
    env_path = RESULTS / "environment.json"
    env = read_json(env_path) if env_path.exists() else {}
    env.update(environment())  # keep notes added by other steps (for example the timing pass summary)
    env.update({"timing": "single thread, sequential, wall clock around router.route() incl. local HTTP call",
                "warmup_requests_per_router": N_WARMUP,
                "fast_router_order": "shuffled per request, seed 42",
                "llm_router_order": "separate passes, pass order shuffled with seed 42"})
    write_json(env_path, env)
    t0 = time.time()
    if mode == "fast":
        run_fast(routers, test, dev)
    elif mode == "llm":
        run_llm(routers, LLM, test, dev, "test")
    elif mode == "llm-dev":
        # Warm-up uses the last dev items so the first scored items are not the warm-up ones.
        run_llm(routers, ["R3 LLM few-shot"], dev, dev[::-1], "dev")
    elif mode == "timing":
        run_timing(routers, test, dev)
    else:
        raise SystemExit(f"unknown mode {mode}")
    print(f"{mode} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
