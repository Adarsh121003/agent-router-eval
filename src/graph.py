"""A small LangGraph assistant: router node -> 5 agent nodes, plus a "none" node that asks a clarifying question.

The agents are stubs that return a templated answer and their name; the point is the routing step.
Running this script sends the whole test set through the graph with the chosen router and checks that
the graph gives the same route as the router alone (from the logged run in data/runs/).

  python -I src/graph.py                      uses "R7 gate + cascade" (live: distance gate, then R5, then R3 when R5 is unsure)
  python -I src/graph.py "R4 embedding centroid"

Writes results/graph.mmd (Mermaid diagram) and results/graph_check.json.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

from langgraph.graph import END, START, StateGraph
from tqdm import tqdm

from build import build_all
from common import AGENTS, DATA, EVAL, NONE, RESULTS, read_json, read_jsonl, write_json
from routers import CascadeRouter, GatedCascadeRouter

RUNS = DATA / "runs"

AGENT_TEMPLATES = {
    "cards": "Card desk here. I can help with ordering, activating, blocking or replacing your card.",
    "payments": "Payments desk here. I can check the status of a payment, transfer, direct debit or refund.",
    "topup_cash": "Top-up and cash desk here. I can help with top-ups, cash withdrawals and ATMs.",
    "account": "Account desk here. I can help with identity checks, personal details and account settings.",
    "fees_fx": "Fees and exchange desk here. I can explain fees, charges and exchange rates.",
}
CLARIFY = ("Sorry, I can only help with cards, payments, top-ups and cash, your account, and fees or "
           "exchange rates. Could you tell me more about what you need?")


class State(TypedDict, total=False):
    text: str
    route: str
    agent: str
    answer: str


def build_graph(router):
    def route_node(state: State) -> State:
        return {"route": router.route(state["text"])["route"]}

    def make_agent(name: str):
        def agent_node(state: State) -> State:
            return {"agent": name, "answer": AGENT_TEMPLATES[name]}
        return agent_node

    def none_node(state: State) -> State:
        return {"agent": NONE, "answer": CLARIFY}

    g = StateGraph(State)
    g.add_node("router", route_node)
    for a in AGENTS:
        g.add_node(a, make_agent(a))
        g.add_edge(a, END)
    g.add_node(NONE, none_node)
    g.add_edge(NONE, END)
    g.add_edge(START, "router")
    # Any route the graph does not know (for example an invalid LLM output) goes to the clarifying node.
    g.add_conditional_edges("router", lambda s: s["route"] if s["route"] in AGENTS else NONE,
                            {a: a for a in AGENTS + [NONE]})
    return g.compile()


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "R7 gate + cascade"
    routers, _ = build_all(verbose=False)
    tuning = read_json(RESULTS / "tuning.json")
    r6 = "R6 cascade (R5 -> R3)"
    routers[r6] = CascadeRouter(r6, routers["R5 logreg (all)"], routers["R3 LLM few-shot"],
                                tuning[r6]["threshold_on_R5_score"])
    routers["R7 gate + cascade"] = GatedCascadeRouter(
        "R7 gate + cascade", routers["R4 embedding centroid"], routers[r6],
        tuning["R7 gate + cascade"]["gate_threshold_on_centroid_similarity"])
    app = build_graph(routers[name])
    (RESULTS / "graph.mmd").write_text(app.get_graph().draw_mermaid(), encoding="utf-8")

    logged = {r["id"]: r["route"] for p in RUNS.glob("*_test.jsonl") for r in read_jsonl(p) if r["router"] == name}
    test = read_jsonl(EVAL / "test.jsonl")
    same, diffs = 0, []
    for item in tqdm(test, desc="graph"):
        out = app.invoke({"text": item["text"]})
        expected = logged[item["id"]] if logged[item["id"]] in AGENTS else NONE
        if out["agent"] == expected:
            same += 1
        else:
            diffs.append({"id": item["id"], "graph": out["agent"], "router_alone": logged[item["id"]]})
    res = {"router": name, "n": len(test), "same_route": same, "different": len(diffs), "differences": diffs[:20]}
    write_json(RESULTS / "graph_check.json", res)
    print(f"{name}: graph agrees with router alone on {same}/{len(test)}")


if __name__ == "__main__":
    main()
