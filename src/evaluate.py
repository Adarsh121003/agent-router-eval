"""Score every router on the test set.

Reads data/runs/*.jsonl and eval/test.jsonl. Writes:
  results/summary.csv, results/summary.md   main table
  results/stats.json                         bootstrap CIs and McNemar tests
  results/predictions.csv                    one row per test request, one column per router
  results/confusion_<router>.csv             confusion matrices (gold rows, predicted columns)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np
import pandas as pd

from common import DATA, EVAL, NONE, RESULTS, ROUTES, read_json, read_jsonl, write_json
from metrics import bootstrap_ci, holm, mcnemar_exact, percentile_ms, summarize

RUNS = DATA / "runs"
ORDER = [
    "R1 keywords",
    "R2 LLM zero-shot",
    "R3 LLM few-shot",
    "R4 embedding centroid",
    "R5 logreg (10/intent)",
    "R5 logreg (50/intent)",
    "R5 logreg (all)",
    "R6 cascade (R5 -> R3)",
    "R7 gate + cascade",
]
LLM_ROUTERS = {"R2 LLM zero-shot", "R3 LLM few-shot"}


def file_slug(name: str) -> str:
    """'R5 logreg (50/intent)' -> 'R5_logreg_50_intent'."""
    return "_".join("".join(ch if ch.isalnum() else " " for ch in name).split())


def load_runs() -> pd.DataFrame:
    rows = []
    for p in sorted(RUNS.glob("*_test.jsonl")):
        if p.name != "timing_test.jsonl":  # the latency-only pass is read separately
            rows.extend(read_jsonl(p))
    return pd.DataFrame(rows)


def latency_for(name: str, df: pd.DataFrame, timing: pd.DataFrame) -> tuple[list[float], str, float]:
    """Latencies from the quiet-machine timing pass when it exists, else from the main run."""
    if name.startswith("R6") and len(timing) and {"R5 logreg (all)", "R3 LLM few-shot"} <= set(timing["router"]):
        # Cascade latency per timed request: R5 time, plus R3 time when R5's score is below the cascade threshold.
        t = read_json(RESULTS / "tuning.json")[name]["threshold_on_R5_score"]
        r5 = timing[timing["router"] == "R5 logreg (all)"].set_index("id")
        r3 = timing[timing["router"] == "R3 LLM few-shot"].set_index("id")
        lat = [r5.at[i, "latency_s"] + (r3.at[i, "latency_s"] if r5.at[i, "score"] < t else 0.0) for i in r5.index]
        return lat, "timing pass (quiet machine), R5 + R3 when escalated", float(r5["load1"].median())
    if name.startswith("R7") and len(timing) and {"R4 embedding centroid", "R5 logreg (all)", "R3 LLM few-shot"} <= set(timing["router"]):
        # Gate uses the same embedding as R5, so its cost is one dot product; the LLM is called only when
        # the request passes the gate and R5 is unsure.
        tu = read_json(RESULTS / "tuning.json")[name]
        r4 = timing[timing["router"] == "R4 embedding centroid"].set_index("id")
        r5 = timing[timing["router"] == "R5 logreg (all)"].set_index("id")
        r3 = timing[timing["router"] == "R3 LLM few-shot"].set_index("id")
        lat = [r5.at[i, "latency_s"] + (r3.at[i, "latency_s"] if (r4.at[i, "score"] >= tu["gate_threshold_on_centroid_similarity"]
               and r5.at[i, "score"] < tu["cascade_threshold_on_R5_score"]) else 0.0) for i in r5.index]
        return lat, "timing pass (quiet machine), R5 + R3 when escalated", float(r5["load1"].median())
    if len(timing) and name in set(timing["router"]):
        t = timing[timing["router"] == name]
        return t["latency_s"].tolist(), "timing pass (quiet machine)", float(t["load1"].median())
    return df["latency_s"].tolist(), "main run (machine shared with other jobs)", float(df["load1"].median())


def main() -> None:
    test = read_jsonl(EVAL / "test.jsonl")
    gold = {r["id"]: r["route"] for r in test}
    ids = [r["id"] for r in test]
    runs = load_runs()
    timing = pd.DataFrame(read_jsonl(RUNS / "timing_test.jsonl"))
    present = [n for n in ORDER if n in set(runs["router"])]

    table, correct, preds = [], {}, {}
    for name in present:
        df = runs[runs["router"] == name].drop_duplicates("id", keep="last").set_index("id")
        missing = [i for i in ids if i not in df.index]
        if missing:
            print(f"{name}: {len(missing)} of {len(ids)} test requests not run yet, skipped")
            continue
        df = df.loc[ids]
        p = df["route"].tolist()
        g = [gold[i] for i in ids]
        s = summarize(p, g)
        c = np.array([a == b for a, b in zip(p, g)], dtype=float)
        lo, hi = bootstrap_ci(c)
        calls = float(df["llm_calls"].sum()) / len(ids) * 1000
        lat, source, load = latency_for(name, df, timing)
        row = {"router": name, **s, "accuracy_all_ci_low": lo, "accuracy_all_ci_high": hi,
               "latency_p50_ms": percentile_ms(lat, 50), "latency_p95_ms": percentile_ms(lat, 95),
               "latency_source": source, "latency_n": len(lat), "load1_median_during_timing": load,
               "llm_calls_per_1000": calls}
        if "prompt_tokens" in df:
            pt = df["prompt_tokens"].dropna()
            row["mean_prompt_tokens_evaluated"] = float(pt.mean()) if len(pt) else None
        table.append(row)
        correct[name] = c
        preds[name] = p
        conf = pd.crosstab(pd.Series(g, name="gold"), pd.Series(p, name="predicted"))
        cols = [c_ for c_ in ROUTES + ["invalid"] if c_ in conf.columns]
        conf.reindex(index=ROUTES, columns=cols, fill_value=0).to_csv(RESULTS / f"confusion_{file_slug(name)}.csv")

    summary = pd.DataFrame(table)
    summary.to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")

    # Main comparison: best LLM router vs best non-LLM router (by accuracy on all 1,000 requests),
    # plus each LLM router vs the best non-LLM router, Holm-corrected.
    stats: dict = {"bootstrap": "percentile, 1,000 resamples, seed 42, over the 1,000 test requests"}
    llm = [n for n in correct if n in LLM_ROUTERS]
    non_llm = [n for n in correct if n not in LLM_ROUTERS and not n.startswith(("R6", "R7"))]
    if llm and non_llm:
        acc = {n: correct[n].mean() for n in correct}
        best_non = max(non_llm, key=acc.get)
        tests = {f"{n} vs {best_non}": mcnemar_exact(correct[n], correct[best_non]) for n in llm}
        if "R6 cascade (R5 -> R3)" in correct:
            tests[f"R6 cascade (R5 -> R3) vs {best_non}"] = mcnemar_exact(correct["R6 cascade (R5 -> R3)"],
                                                                         correct[best_non])
        if "R7 gate + cascade" in correct:
            tests["R7 gate + cascade vs R6 cascade (R5 -> R3)"] = mcnemar_exact(correct["R7 gate + cascade"],
                                                                              correct["R6 cascade (R5 -> R3)"])
        adj = holm([t["p_value"] for t in tests.values()])
        for (k, t), a in zip(tests.items(), adj):
            t["p_holm"] = a
        stats["mcnemar_exact"] = tests
        stats["best_non_llm"] = best_non
        stats["best_llm"] = max(llm, key=acc.get)
    write_json(RESULTS / "stats.json", stats)

    pred_df = pd.DataFrame({"id": ids, "text": [r["text"] for r in test], "gold": [gold[i] for i in ids]})
    for n, p in preds.items():
        pred_df[n] = p
    pred_df.to_csv(RESULTS / "predictions.csv", index=False)

    write_summary_md(summary, stats)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["router", "accuracy_all", "accuracy_in_scope", "macro_f1_agents", "none_recall",
                       "none_precision", "invalid", "latency_p50_ms", "latency_p95_ms",
                       "llm_calls_per_1000"]].round(3).to_string(index=False))


def write_summary_md(summary: pd.DataFrame, stats: dict) -> None:
    lines = [
        "# Results on the test set (1,000 requests: 800 in-scope, 200 out-of-scope)",
        "",
        "| Router | Accuracy, all (95% CI) | Accuracy, in-scope | Macro-F1 (agents) | `none` recall | "
        "`none` precision | Invalid outputs | p50 ms | p95 ms | LLM calls / 1,000 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['router']} | {r['accuracy_all']:.1%} ({r['accuracy_all_ci_low']:.1%}-{r['accuracy_all_ci_high']:.1%})"
            f" | {r['accuracy_in_scope']:.1%} | {r['macro_f1_agents']:.3f} | {r['none_recall']:.1%}"
            f" | {r['none_precision']:.1%} | {int(r['invalid'])} | {r['latency_p50_ms']:.1f}"
            f" | {r['latency_p95_ms']:.1f} | {r['llm_calls_per_1000']:.0f} |"
        )
    if "mcnemar_exact" in stats:
        lines += ["", "Exact McNemar tests (Holm-corrected):", ""]
        for k, t in stats["mcnemar_exact"].items():
            lines.append(f"- {k}: only first right {t['only_a_correct']}, only second right "
                         f"{t['only_b_correct']}, p = {t['p_value']:.2g}, Holm p = {t['p_holm']:.2g}")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
