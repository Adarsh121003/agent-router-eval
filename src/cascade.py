"""R6 cascade: the R5 classifier (all data) answers when it is confident; otherwise the request goes to R3.

The cascade threshold is tuned on the dev set (R5 scores from cached embeddings + R3 dev outputs from
`run.py llm-dev`). On the test set the cascade is built from the logged R5 and R3 runs, so it uses
exactly the same routing decisions; its latency per request is R5's latency plus R3's latency when the
request is sent on to the LLM.

R7 adds a distance gate in front of R6: if the request's cosine similarity to the nearest agent centroid
(the R4 score, computed from the same embedding) is below a dev-tuned threshold, the route is "none" and
no LLM call is made. This targets off-topic requests that the classifier is confidently wrong about.

Writes data/runs/R6_test.jsonl, data/runs/R7_test.jsonl, results/cascade_dev_curve.csv, results/gate_dev_curve.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np
import pandas as pd

from build import build_all
from common import DATA, EVAL, RESULTS, read_json, read_jsonl, write_json, write_jsonl
from ollama_client import EmbeddingCache

RUNS = DATA / "runs"
NAME = "R6 cascade (R5 -> R3)"
GATED = "R7 gate + cascade"


def cascade(r5_pred: list[str], r5_score: np.ndarray, r3_pred: list[str], threshold: float) -> tuple[list[str], np.ndarray]:
    """Return (routes, escalated mask). Escalate when the R5 score is below the threshold."""
    esc = np.asarray(r5_score) < threshold
    routes = [r3 if e else r5 for r5, r3, e in zip(r5_pred, r3_pred, esc)]
    return routes, esc


def tune_cascade(r5_pred, r5_score, r3_pred, gold) -> tuple[float, pd.DataFrame]:
    """Threshold on the R5 score that maximises dev accuracy; ties go to fewer LLM calls."""
    rows = []
    for t in np.unique(np.concatenate([[0.0, 1.01], r5_score])):
        routes, esc = cascade(r5_pred, r5_score, r3_pred, t)
        rows.append({"threshold": float(t), "dev_accuracy_all": float(np.mean([p == g for p, g in zip(routes, gold)])),
                     "share_to_llm": float(esc.mean())})
    curve = pd.DataFrame(rows)
    best = curve.sort_values(["dev_accuracy_all", "share_to_llm"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), curve


def tune_gate(base_routes: list[str], gate_score: np.ndarray, gold: list[str]) -> tuple[float, pd.DataFrame]:
    """Threshold on the centroid similarity below which the route becomes "none"; maximises dev accuracy,
    ties go to the lowest threshold (fewest forced "none")."""
    rows = []
    for t in np.unique(np.concatenate([[0.0], gate_score])):
        routes = ["none" if g < t else r for r, g in zip(base_routes, gate_score)]
        rows.append({"threshold": float(t), "dev_accuracy_all": float(np.mean([p == g for p, g in zip(routes, gold)])),
                     "share_gated": float(np.mean(gate_score < t))})
    curve = pd.DataFrame(rows)
    best = curve.sort_values(["dev_accuracy_all", "threshold"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), curve


def main() -> None:
    routers, _ = build_all(verbose=False)
    r5 = routers["R5 logreg (all)"]
    dev = read_jsonl(EVAL / "dev.jsonl")
    r3_dev = {r["id"]: r["route"] for r in read_jsonl(RUNS / "R3_dev.jsonl")}
    if len(r3_dev) < len(dev):
        raise SystemExit(f"R3 dev run incomplete ({len(r3_dev)}/{len(dev)}); run `python -I src/run.py llm-dev`")

    # R5's own decision (with its "none" threshold) is what the cascade keeps when R5 is confident.
    X_dev = EmbeddingCache().get([r["text"] for r in dev], progress=False)
    _, dev_score = r5.scores(X_dev)
    dev_pred = [r5.route_vector(v)["route"] for v in X_dev]
    gold = [r["route"] for r in dev]
    t, curve = tune_cascade(dev_pred, dev_score, [r3_dev[r["id"]] for r in dev], gold)
    curve.to_csv(RESULTS / "cascade_dev_curve.csv", index=False, float_format="%.4f")

    fast = pd.DataFrame(read_jsonl(RUNS / "fast_test.jsonl"))
    r5_test = fast[fast["router"] == "R5 logreg (all)"].set_index("id")
    r3_test = pd.DataFrame(read_jsonl(RUNS / "R3_test.jsonl")).drop_duplicates("id", keep="last").set_index("id")
    test = read_jsonl(EVAL / "test.jsonl")
    out = []
    for item in test:
        a = r5_test.loc[item["id"]]
        esc = a["score"] < t
        b = r3_test.loc[item["id"]] if esc else None
        out.append({"id": item["id"], "router": NAME,
                    "route": b["route"] if esc else a["route"],
                    "escalated": bool(esc), "latency_s": float(a["latency_s"] + (b["latency_s"] if esc else 0.0)),
                    "llm_calls": int(esc), "load1": float(a["load1"])})
    write_jsonl(RUNS / "R6_test.jsonl", out)
    share = np.mean([r["escalated"] for r in out])
    tuning = read_json(RESULTS / "tuning.json")
    tuning[NAME] = {"threshold_on_R5_score": t,
                    "dev_accuracy_all": float(curve.loc[curve["threshold"] == t, "dev_accuracy_all"].iloc[0]),
                    "dev_share_to_llm": float(curve.loc[curve["threshold"] == t, "share_to_llm"].iloc[0]),
                    "test_share_to_llm": float(share)}
    # ---- R7: distance gate in front of the cascade.
    r4 = routers["R4 embedding centroid"]
    _, dev_gate = r4.scores(X_dev)
    dev_r6, _ = cascade(dev_pred, dev_score, [r3_dev[r["id"]] for r in dev], t)
    tg, gate_curve = tune_gate(dev_r6, dev_gate, gold)
    gate_curve.to_csv(RESULTS / "gate_dev_curve.csv", index=False, float_format="%.4f")
    r4_test = fast[fast["router"] == "R4 embedding centroid"].set_index("id")
    out7 = []
    for row in out:
        gated = r4_test.at[row["id"], "score"] < tg
        a = r5_test.loc[row["id"]]
        llm = (not gated) and row["escalated"]
        out7.append({"id": row["id"], "router": GATED, "route": "none" if gated else row["route"],
                     "gated": bool(gated), "escalated": bool(llm),
                     "latency_s": float(a["latency_s"] + (r3_test.at[row["id"], "latency_s"] if llm else 0.0)),
                     "llm_calls": int(llm), "load1": float(a["load1"])})
    write_jsonl(RUNS / "R7_test.jsonl", out7)
    sel = gate_curve["threshold"] == tg
    tuning[GATED] = {"gate_threshold_on_centroid_similarity": tg, "cascade_threshold_on_R5_score": t,
                     "dev_accuracy_all": float(gate_curve.loc[sel, "dev_accuracy_all"].iloc[0]),
                     "dev_share_gated": float(gate_curve.loc[sel, "share_gated"].iloc[0]),
                     "test_share_gated": float(np.mean([r["gated"] for r in out7])),
                     "test_share_to_llm": float(np.mean([r["escalated"] for r in out7]))}
    write_json(RESULTS / "tuning.json", tuning)
    print(f"gate threshold {tg:.3f}; dev acc {tuning[GATED]['dev_accuracy_all']:.3f}; gated test "
          f"{tuning[GATED]['test_share_gated']:.1%}; to LLM test {tuning[GATED]['test_share_to_llm']:.1%}")
    print(f"cascade threshold {t:.3f}; dev acc {tuning[NAME]['dev_accuracy_all']:.3f}; "
          f"share to LLM dev {tuning[NAME]['dev_share_to_llm']:.1%}, test {share:.1%}")


if __name__ == "__main__":
    main()
