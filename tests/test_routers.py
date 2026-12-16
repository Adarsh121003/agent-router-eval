import numpy as np
import pytest

from common import AGENTS, NONE, ROUTES
from routers import (
    CentroidRouter,
    KeywordRouter,
    LLMRouter,
    apply_threshold,
    build_system_prompt,
    parse_llm_output,
    pick_few_shot,
    sample_per_intent,
    tune_threshold,
)


@pytest.mark.parametrize(
    "raw,route,err",
    [
        ('{"agent": "cards"}', "cards", None),
        ('{"agent": " Fees_FX "}', "fees_fx", None),
        ('{"agent": "none"}', "none", None),
        ('{"agent": "billing"}', None, "unknown_agent"),
        ('{"route": "cards"}', None, "missing_agent_field"),
        ('{"agent": 3}', None, "agent_not_string"),
        ("cards", None, "bad_json"),
        ('["cards"]', None, "missing_agent_field"),
        ("", None, "bad_json"),
    ],
)
def test_parse_llm_output(raw, route, err):
    assert parse_llm_output(raw) == (route, err)


def test_llm_router_counts_invalid_output_as_error():
    r = LLMRouter("x", "sys", lambda s, u: {"content": "not json"})
    out = r.route("hello")
    assert out["route"] == "invalid" and out["valid"] is False and out["error"] == "bad_json"


def test_apply_threshold():
    assert apply_threshold(["cards", "payments"], np.array([0.9, 0.2]), 0.5) == ["cards", NONE]


def test_tune_threshold_finds_separating_value():
    preds = ["cards", "cards", "payments", "payments"]
    scores = np.array([0.9, 0.8, 0.3, 0.2])
    gold = ["cards", "cards", NONE, NONE]
    t, acc = tune_threshold(preds, scores, gold)
    assert acc == 1.0
    assert 0.3 < t <= 0.8


def test_tune_threshold_zero_when_no_oos():
    t, acc = tune_threshold(["cards", "payments"], np.array([0.4, 0.6]), ["cards", "payments"])
    assert t == 0.0 and acc == 1.0


def test_keyword_router():
    k = KeywordRouter()
    assert k.route("I was charged twice for my coffee")["route"] == "payments"
    assert k.route("What is the exchange rate today?")["route"] == "fees_fx"
    assert k.route("How do I top up my account?")["route"] == "topup_cash"
    assert k.route("I need to verify my identity")["route"] == "account"
    assert k.route("My card has not arrived yet")["route"] == "cards"
    assert k.route("what's the weather like tomorrow")["route"] == NONE


def test_centroid_router_routes_to_nearest_and_refuses_far_vectors():
    X = np.eye(len(AGENTS), 8, dtype=np.float32)
    y = list(AGENTS)
    r = CentroidRouter("c", X, y, embed_fn=lambda t: None)
    r.threshold = 0.5
    assert r.route_vector(X[2])["route"] == AGENTS[2]
    far = np.zeros(8, dtype=np.float32)
    far[-1] = 1.0
    assert r.route_vector(far)["route"] == NONE


def test_prompt_lists_every_route():
    p = build_system_prompt({a: f"desc {a}" for a in AGENTS}, [("hi", NONE)])
    for route in ROUTES:
        assert f"- {route}:" in p
    assert '{"agent": "none"}' in p


def test_pick_few_shot_and_sampling_are_seeded():
    pool = [{"text": f"{a} {i}", "route": a, "intent": f"{a}_{i % 3}"} for a in AGENTS for i in range(10)]
    oos = [{"text": f"oos {i}"} for i in range(10)]
    ex = pick_few_shot(pool, oos)
    assert len(ex) == 2 * (len(AGENTS) + 1)
    assert ex == pick_few_shot(pool, oos)
    assert sum(r == NONE for _, r in ex) == 2
    s = sample_per_intent(pool, 2)
    assert len(s) == 2 * 3 * len(AGENTS)
    assert sample_per_intent(pool, None) == pool


def test_cascade_escalates_only_when_unsure():
    from routers import CascadeRouter, LogRegRouter

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(i * 3, 0.1, size=(10, 4)) for i in range(len(AGENTS))]).astype(np.float32)
    intents = [f"{a}_i" for a in AGENTS for _ in range(10)]
    i2a = {f"{a}_i": a for a in AGENTS}
    vec = {"clear": X[0], "far": np.full(4, 100.0, dtype=np.float32)}
    fast = LogRegRouter("r5", X, intents, i2a, embed_fn=lambda t: np.stack([vec[x] for x in t]))
    llm = LLMRouter("llm", "sys", lambda s, u: {"content": '{"agent": "none"}'})
    c = CascadeRouter("r6", fast, llm, threshold=0.9)
    assert c.route("clear") == {**fast.route_vector(X[0]), "escalated": False, "llm_calls": 0}
    assert c.route("clear")["route"] == AGENTS[0]
    always = CascadeRouter("r6", fast, llm, threshold=1.01)
    out = always.route("clear")
    assert out["escalated"] is True and out["route"] == NONE and out["llm_calls"] == 1


def test_gated_cascade_sends_far_requests_to_none_without_llm():
    from routers import CascadeRouter, GatedCascadeRouter, LogRegRouter

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, size=(10, 8)) + np.eye(8)[i] * 5 for i in range(len(AGENTS))]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    intents = [f"{a}_i" for a in AGENTS for _ in range(10)]
    y = [a for a in AGENTS for _ in range(10)]
    far = np.zeros(8, dtype=np.float32)
    far[-1] = 1.0
    vec = {"near": X[0], "far": far}
    embed = lambda t: np.stack([vec[x] for x in t])
    calls = []
    llm = LLMRouter("llm", "sys", lambda s, u: calls.append(u) or {"content": '{"agent": "cards"}'})
    fast = LogRegRouter("r5", X, intents, {f"{a}_i": a for a in AGENTS}, embed_fn=embed)
    gate = CentroidRouter("r4", X, y, embed_fn=embed)
    r7 = GatedCascadeRouter("r7", gate, CascadeRouter("r6", fast, llm, threshold=0.0), gate_threshold=0.5)
    out = r7.route("far")
    assert out["route"] == NONE and out["gated"] is True and calls == []
    assert r7.route("near")["route"] == AGENTS[0]
