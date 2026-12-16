"""The routers compared in this project.

Every router has `name` and `route(text) -> dict` with at least {"route": <agent or "none">}.
Routers that can fail (the LLM ones) also return {"valid": bool, "error": str | None}.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import AGENTS, NONE, ROUTES, SEED

# ---------------------------------------------------------------- thresholds


def apply_threshold(preds: list[str], scores: np.ndarray, threshold: float) -> list[str]:
    """Replace a prediction with "none" when its confidence score is below the threshold."""
    return [NONE if s < threshold else p for p, s in zip(preds, scores)]


def tune_threshold(preds: list[str], scores: np.ndarray, gold: list[str]) -> tuple[float, float]:
    """Pick the threshold that maximises accuracy (all routes, "none" included) on a dev set.

    Candidates are every observed score (plus 0, which means "never say none").
    Ties go to the lowest threshold, so the router says "none" as rarely as possible.
    Returns (threshold, dev accuracy).
    """
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.concatenate([[0.0], scores]))
    best_t, best_acc = 0.0, -1.0
    for t in candidates:
        acc = float(np.mean([p == g for p, g in zip(apply_threshold(preds, scores, t), gold)]))
        if acc > best_acc + 1e-12:
            best_t, best_acc = float(t), acc
    return best_t, best_acc


# ---------------------------------------------------------------- R1 keyword rules

# Written from the agent definitions in eval/agent_map.json, checked only on the dev set.
# Order matters: the first agent whose pattern matches wins. Strong payment phrases go first
# so that "charged twice" or "refund for a card payment" do not fall into fees or cards.
KEYWORD_RULES: list[tuple[str, str]] = [
    ("payments", r"charged twice|double charge|charged (me )?two times|refund|direct debit"),
    ("fees_fx", r"\bfees?\b|\bcharg(e|ed|es|ing)\b|exchange|currenc|\brates?\b"),
    ("topup_cash", r"top.?up|topping|\bcash\b|\batms?\b|withdraw|cheque|\bdeposit"),
    ("account", r"identit|verif|passcode|password|personal details|\baddress\b|my name|\bphone\b"
                r"|\bage\b|how old|countr|close my account|delete my account|cancel my account"
                r"|terminate|source of (my )?funds|passport|\bid\b"),
    ("payments", r"transfer|payment|\bpaid\b|\bpay\b|purchase|transaction|beneficiary|receiv"
                 r"|send money|sent money|\bsent\b|\bsend\b|declined|pending"),
    ("cards", r"\bcards?\b|\bpin\b|contactless|apple pay|google pay|\bvisa\b|mastercard"),
]
_KEYWORD_RE = [(a, re.compile(p, re.IGNORECASE)) for a, p in KEYWORD_RULES]


class KeywordRouter:
    name = "R1 keywords"

    def route(self, text: str) -> dict:
        for agent, rx in _KEYWORD_RE:
            if rx.search(text):
                return {"route": agent}
        return {"route": NONE}


# ---------------------------------------------------------------- R2 / R3 LLM routers

NONE_DESCRIPTION = (
    "The message is not about any of the topics above (for example weather, travel, cooking, "
    "music, small talk), or no agent can handle it."
)


def build_system_prompt(descriptions: dict[str, str], examples: list[tuple[str, str]] | None = None) -> str:
    lines = [
        "You are the router of a bank's customer support assistant.",
        "Read the customer message and choose the one agent that should handle it.",
        "",
        "Agents:",
    ]
    for a in AGENTS:
        lines.append(f"- {a}: {descriptions[a]}")
    lines.append(f"- {NONE}: {NONE_DESCRIPTION}")
    lines += [
        "",
        'Reply with JSON only, exactly in this form: {"agent": "<name>"}',
        f"where <name> is one of: {', '.join(ROUTES)}.",
    ]
    if examples:
        lines += ["", "Examples:"]
        for text, route in examples:
            lines.append(f"Message: {text}")
            lines.append(json.dumps({"agent": route}))
    return "\n".join(lines)


def parse_llm_output(raw: str) -> tuple[str | None, str | None]:
    """Return (route, error). Invalid outputs give route None and an error label.

    Accepted: a JSON object with a string field "agent" whose value, lower-cased and stripped,
    is a known route. Nothing else is repaired or guessed.
    """
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, "bad_json"
    if not isinstance(obj, dict) or "agent" not in obj:
        return None, "missing_agent_field"
    val = obj["agent"]
    if not isinstance(val, str):
        return None, "agent_not_string"
    val = val.strip().lower()
    if val not in ROUTES:
        return None, "unknown_agent"
    return val, None


def pick_few_shot(train_pool: list[dict], oos_pool: list[dict], per_route: int = 2,
                  seed: int = SEED) -> list[tuple[str, str]]:
    """per_route random examples per agent from the train pool, plus per_route "none" examples
    from the CLINC train split (never from the test set). Order is shuffled with the seed."""
    rng = random.Random(seed)
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in train_pool:
        by_agent[r["route"]].append(r)
    ex = [(r["text"], a) for a in AGENTS for r in rng.sample(by_agent[a], per_route)]
    ex += [(r["text"], NONE) for r in rng.sample(oos_pool, per_route)]
    rng.shuffle(ex)
    return ex


class LLMRouter:
    def __init__(self, name: str, system_prompt: str, chat_fn: Callable[[str, str], dict]) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.chat_fn = chat_fn

    def route(self, text: str) -> dict:
        out = self.chat_fn(self.system_prompt, text)
        route, err = parse_llm_output(out["content"])
        return {
            "route": route if route is not None else "invalid",
            "valid": route is not None,
            "error": err,
            "raw": out["content"],
            "prompt_tokens": out.get("prompt_tokens"),
            "output_tokens": out.get("output_tokens"),
            "llm_calls": 1,
        }


# ---------------------------------------------------------------- R4 embedding centroids


class CentroidRouter:
    """Cosine similarity to each agent's centroid; "none" below a threshold tuned on dev."""

    def __init__(self, name: str, X: np.ndarray, y: list[str], embed_fn: Callable[[list[str]], np.ndarray]):
        self.name = name
        self.embed_fn = embed_fn
        cents = []
        for a in AGENTS:
            c = X[np.array([lab == a for lab in y])].mean(axis=0)
            cents.append(c / np.linalg.norm(c))
        self.centroids = np.stack(cents)
        self.threshold = 0.0

    def scores(self, X: np.ndarray) -> tuple[list[str], np.ndarray]:
        sims = X @ self.centroids.T
        idx = sims.argmax(axis=1)
        return [AGENTS[i] for i in idx], sims.max(axis=1)

    def fit_threshold(self, X_dev: np.ndarray, y_dev: list[str]) -> float:
        preds, s = self.scores(X_dev)
        self.threshold, acc = tune_threshold(preds, s, y_dev)
        return acc

    def route_vector(self, v: np.ndarray) -> dict:
        preds, s = self.scores(v[None, :])
        return {"route": apply_threshold(preds, s, self.threshold)[0], "score": float(s[0])}

    def route(self, text: str) -> dict:
        return self.route_vector(self.embed_fn([text])[0])


# ---------------------------------------------------------------- R5 logistic regression


def sample_per_intent(rows: list[dict], k: int | None, seed: int = SEED) -> list[dict]:
    """Up to k random rows per Banking77 intent (all rows when k is None)."""
    if k is None:
        return list(rows)
    rng = random.Random(seed)
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_intent[r["intent"]].append(r)
    out = []
    for intent in sorted(by_intent):
        items = by_intent[intent]
        out.extend(rng.sample(items, min(k, len(items))))
    return out


class LogRegRouter:
    """Logistic regression on embeddings, trained on the 77 Banking77 intent labels.

    An agent's probability is the sum of the probabilities of its intents. The router picks the most
    probable agent and says "none" when that probability is below a threshold tuned on dev.
    (Training directly on the 5 agent labels was clearly worse on the dev set; see results/tuning.json.)
    """

    def __init__(self, name: str, X: np.ndarray, intents: list[str], intent_to_agent: dict[str, str],
                 embed_fn: Callable[[list[str]], np.ndarray], C: float = 10.0):
        self.name = name
        self.embed_fn = embed_fn
        self.clf = LogisticRegression(C=C, max_iter=5000, random_state=SEED)
        self.clf.fit(X, intents)
        owner = np.array([intent_to_agent[i] for i in self.clf.classes_])
        # (n_intents, n_agents) 0/1 matrix that sums intent probabilities into agent probabilities.
        self.to_agent = np.stack([(owner == a).astype(float) for a in AGENTS], axis=1)
        self.threshold = 0.0

    def scores(self, X: np.ndarray) -> tuple[list[str], np.ndarray]:
        p = self.clf.predict_proba(X) @ self.to_agent
        return [AGENTS[i] for i in p.argmax(axis=1)], p.max(axis=1)

    def fit_threshold(self, X_dev: np.ndarray, y_dev: list[str]) -> float:
        preds, s = self.scores(X_dev)
        self.threshold, acc = tune_threshold(preds, s, y_dev)
        return acc

    def route_vector(self, v: np.ndarray) -> dict:
        preds, s = self.scores(v[None, :])
        return {"route": apply_threshold(preds, s, self.threshold)[0], "score": float(s[0])}

    def route(self, text: str) -> dict:
        return self.route_vector(self.embed_fn([text])[0])


# ---------------------------------------------------------------- R6 cascade


class CascadeRouter:
    """R5 answers when its top agent probability is at least `threshold`; otherwise the LLM router decides."""

    def __init__(self, name: str, fast: LogRegRouter, llm: LLMRouter, threshold: float):
        self.name = name
        self.fast = fast
        self.llm = llm
        self.threshold = threshold

    def route(self, text: str) -> dict:
        v = self.fast.embed_fn([text])[0]
        _, s = self.fast.scores(v[None, :])
        if s[0] >= self.threshold:
            return {**self.fast.route_vector(v), "escalated": False, "llm_calls": 0}
        out = self.llm.route(text)
        return {**out, "score": float(s[0]), "escalated": True}


class GatedCascadeRouter:
    """R7: "none" when the embedding is far from every agent centroid; otherwise the R6 cascade.

    The gate reuses the classifier's embedding, so it adds one small matrix product and no extra call.
    """

    def __init__(self, name: str, gate: CentroidRouter, cascade: CascadeRouter, gate_threshold: float):
        self.name = name
        self.gate = gate
        self.cascade = cascade
        self.gate_threshold = gate_threshold

    def route(self, text: str) -> dict:
        v = self.cascade.fast.embed_fn([text])[0]
        _, sim = self.gate.scores(v[None, :])
        if sim[0] < self.gate_threshold:
            return {"route": NONE, "gated": True, "escalated": False, "llm_calls": 0}
        _, s = self.cascade.fast.scores(v[None, :])
        if s[0] >= self.cascade.threshold:
            return {**self.cascade.fast.route_vector(v), "gated": False, "escalated": False, "llm_calls": 0}
        return {**self.cascade.llm.route(text), "gated": False, "escalated": True}
