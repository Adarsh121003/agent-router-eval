"""Charts for the README (static PNG, light background).

  results/accuracy_vs_latency.png   accuracy (95% CI) vs p50 latency, one point per router
  results/r5_learning_curve.png     R5 with 10 / 50 / all training examples per intent
  results/confusion.png             agent confusion matrices for R2 (LLM) and R7 (gate + cascade)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, ROUTES, read_json

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
FAMILY = {"R1": ("Keyword rules", GRAY), "R2": ("LLM (qwen2.5:3b)", BLUE), "R3": ("LLM (qwen2.5:3b)", BLUE),
          "R4": ("Embeddings (nomic-embed-text)", ORANGE), "R5": ("Embeddings (nomic-embed-text)", ORANGE),
          "R6": ("Cascades: classifier, LLM if unsure", AQUA),
          "R7": ("Cascades: classifier, LLM if unsure", AQUA)}
FOOT = ("Test set: 1,000 requests (800 Banking77 in-scope, 200 CLINC150 out-of-scope). Latency: 200 requests, "
        "laptop CPU (i7-1185G7), local Ollama.")

plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def short(name: str) -> str:
    return (name.replace("LLM ", "").replace("embedding ", "").replace("logreg ", "logreg ")
            .replace(" (R5 -> R3)", "").replace("R7 gate + cascade", "R7 distance gate + cascade"))


def accuracy_vs_latency(s: pd.DataFrame, out: Path | None = None, figsize=(9, 5.6), footnote: bool = True,
                        label_size: float = 9.5) -> None:
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    # Label offsets (points) chosen by hand so labels do not collide.
    offsets = {"R1": (8, -4), "R2 LLM zero-shot": (-10, -4), "R3 LLM few-shot": (-10, -4),
               "R4 embedding centroid": (8, -14), "R5 logreg (10/intent)": (-10, 2),
               "R5 logreg (50/intent)": (8, -4), "R5 logreg (all)": (8, 6), "R6": (8, -4),
               "R7": (8, -4)}
    seen = set()
    for _, r in s.iterrows():
        fam, color = FAMILY[r["router"][:2]]
        x = r["latency_p50_ms"]
        y = r["accuracy_all"] * 100
        lo, hi = r["accuracy_all_ci_low"] * 100, r["accuracy_all_ci_high"] * 100
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=1.5, capsize=0, alpha=0.6)
        ax.scatter(x, y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3,
                   label=fam if fam not in seen else None)
        seen.add(fam)
        key = next((k for k in offsets if r["router"].startswith(k)), None)
        dx, dy = offsets.get(key, (8, -4))
        ha = "right" if dx < 0 else "left"
        ax.annotate(short(r["router"]), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=label_size, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 5000)
    ax.set_ylim(78, 97)
    ax.set_xlabel("Median latency per request, ms (log scale)")
    ax.set_ylabel("Routing accuracy, all 1,000 requests (%)")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=label_size)
    if footnote:
        ax.set_title("Routing accuracy vs latency (bars: 95% bootstrap CI)", loc="left", fontsize=13, pad=12)
        fig.text(0.01, 0.01, FOOT + " R6/R7 p50 is mostly the classifier; their p95 includes LLM calls.",
                 fontsize=7.5, color=TEXT2, wrap=True)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out or RESULTS / "accuracy_vs_latency.png")
    plt.close(fig)


def learning_curve(s: pd.DataFrame, tuning: dict) -> None:
    rows = [("R5 logreg (10/intent)", "10"), ("R5 logreg (50/intent)", "50"), ("R5 logreg (all)", "all")]
    labels = [f"{lab}\n({tuning[n]['train_examples']:,} examples)" for n, lab in rows]
    d = s.set_index("router")
    series = [("accuracy_in_scope", "In-scope accuracy", BLUE), ("accuracy_all", "Accuracy, all", ORANGE),
              ("none_recall", "Out-of-scope caught (none recall)", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    x = np.arange(len(rows))
    for col, lab, color in series:
        y = [d.loc[n, col] * 100 for n, _ in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2)
        ax.annotate(f"{lab}  {y[-1]:.1f}%", (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=TEXT)
    r2 = d.loc["R2 LLM zero-shot", "accuracy_all"] * 100
    ax.axhline(r2, color=GRAY, linestyle="--", linewidth=1.2)
    ax.annotate(f"LLM zero-shot (R2), accuracy all  {r2:.1f}%", (2, r2), xytext=(0, -14),
                textcoords="offset points", ha="right", fontsize=9, color=TEXT2)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.2, 3.3)
    ax.set_ylim(60, 100)
    ax.set_xlabel("Training examples per Banking77 intent")
    ax.set_ylabel("%")
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Small classifier (R5): how much training data it needs", loc="left", fontsize=13, pad=12)
    fig.text(0.01, 0.01, "Test set: 1,000 requests (800 in-scope, 200 out-of-scope). Thresholds tuned on a "
             "separate 500-request dev set.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "r5_learning_curve.png")
    plt.close(fig)


def confusion() -> None:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe3fa", "#7fb3ee", BLUE, "#0f4c95"])
    panels = [("R2_LLM_zero_shot", "R2 LLM zero-shot"), ("R7_gate_cascade", "R7 distance gate + cascade")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=150)
    for ax, (slug, title) in zip(axes, panels):
        m = pd.read_csv(RESULTS / f"confusion_{slug}.csv", index_col=0).reindex(columns=ROUTES, fill_value=0)
        frac = m.div(m.sum(axis=1), axis=0)
        ax.imshow(frac.values, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(ROUTES)):
            for j in range(len(ROUTES)):
                v = int(m.values[i, j])
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                            color="white" if frac.values[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(ROUTES)), ROUTES, rotation=35, ha="right")
        ax.set_yticks(range(len(ROUTES)), ROUTES)
        ax.set_xlabel("Predicted route")
        ax.set_ylabel("Correct route")
        ax.set_title(title, loc="left", fontsize=12)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Where requests go (counts; shading = share of the row)", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, "Test set: 160 requests per agent, 200 out-of-scope (correct route: none).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(RESULTS / "confusion.png")
    plt.close(fig)


def main() -> None:
    s = pd.read_csv(RESULTS / "summary.csv")
    tuning = read_json(RESULTS / "tuning.json")
    accuracy_vs_latency(s)
    learning_curve(s, tuning)
    confusion()
    print("charts written")


if __name__ == "__main__":
    main()
