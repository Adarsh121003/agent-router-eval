"""Scoring: accuracy, macro-F1, out-of-scope precision/recall, latency percentiles, bootstrap CI, McNemar."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from common import AGENTS, NONE, SEED


def accuracy(pred: list[str], gold: list[str]) -> float:
    return float(np.mean([p == g for p, g in zip(pred, gold)])) if gold else float("nan")


def f1_for(label: str, pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Precision, recall and F1 for one label. Any other prediction (including "invalid") is a miss."""
    tp = sum(p == label and g == label for p, g in zip(pred, gold))
    fp = sum(p == label and g != label for p, g in zip(pred, gold))
    fn = sum(p != label and g == label for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def macro_f1_agents(pred: list[str], gold: list[str]) -> float:
    """Macro-F1 over the five agents, computed on in-scope requests only.

    Predictions of "none" or "invalid" on in-scope requests count as false negatives.
    """
    pairs = [(p, g) for p, g in zip(pred, gold) if g != NONE]
    p_in = [p for p, _ in pairs]
    g_in = [g for _, g in pairs]
    return float(np.mean([f1_for(a, p_in, g_in)[2] for a in AGENTS]))


def summarize(pred: list[str], gold: list[str]) -> dict:
    in_idx = [i for i, g in enumerate(gold) if g != NONE]
    oos_idx = [i for i, g in enumerate(gold) if g == NONE]
    none_p, none_r, none_f1 = f1_for(NONE, pred, gold)
    return {
        "n": len(gold),
        "accuracy_all": accuracy(pred, gold),
        "accuracy_in_scope": accuracy([pred[i] for i in in_idx], [gold[i] for i in in_idx]),
        "macro_f1_agents": macro_f1_agents(pred, gold),
        "none_precision": none_p,
        "none_recall": none_r,
        "none_f1": none_f1,
        # Share of out-of-scope requests sent to a real agent (an "invalid" output is not counted here).
        "oos_sent_to_agent": float(np.mean([pred[i] in AGENTS for i in oos_idx])) if oos_idx else float("nan"),
        # Share of in-scope requests wrongly refused with "none".
        "in_scope_refused": float(np.mean([pred[i] == NONE for i in in_idx])) if in_idx else float("nan"),
        "invalid": int(sum(p not in AGENTS and p != NONE for p in pred)),
    }


def percentile_ms(seconds: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(seconds) * 1000.0, q))


def bootstrap_ci(correct: np.ndarray, n_resamples: int = 1000, seed: int = SEED,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a 0/1 vector."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=float)
    n = len(correct)
    means = np.array([correct[rng.integers(0, n, n)].mean() for _ in range(n_resamples)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired 0/1 outcomes."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5, alternative="two-sided").pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
