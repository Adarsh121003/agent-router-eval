# Routing in a multi-agent assistant: LLM vs embeddings vs a small classifier

In a multi-agent assistant, a router decides which specialist agent gets each request. Many demos route with an LLM call. This repo measures, on public data, whether that is the best choice: a small local LLM against keyword rules, an embedding router, a tiny trained classifier and cascades of them, including requests that no agent should take.

## Short answer

On 1,000 test requests (800 banking requests for 5 agents, 200 out-of-scope), on a laptop CPU:

- A **logistic regression on embeddings** (R5) routed **89.7%** correctly, against **86.4%** for the best LLM router (`qwen2.5:3b`, zero-shot), at **36 ms** median latency instead of **1.37 s**. The difference is significant (exact McNemar, Holm p = 0.014).
- The LLM was better at saying "none of my agents can handle this": it caught 94-98.5% of out-of-scope requests, the classifier only 80%.
- A **cascade** (classifier first, LLM only when the classifier is unsure, R6) reached **92.2%** with **22%** of requests going to the LLM. Its weak spot: off-topic requests the classifier is confidently wrong about ("when will tofu expire" -> cards).
- Adding a **distance gate** in front (R7: if a request is far from every agent, answer `none` at once) fixed most of those: **94.6%** correct, **7.5%** of requests reach the LLM, 36 ms median and 1.13 s p95 latency. The gate sent 171 requests to `none` and none of them was a real banking request. R7 was designed after reading R6's test failures, so treat its number as somewhat optimistic (see "Limits").

![Accuracy vs latency](results/accuracy_vs_latency.png)

## Setup

**Agents.** The 77 intents of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) are grouped into 5 agents by fixed rules, applied in order: `fees_fx` (fees, charges, exchange rates; 13 intents), `topup_cash` (top-ups, cash, ATMs; 14), `account` (identity, personal details, eligibility, closing; 10), `cards` (the card itself; 22), `payments` (card payments, transfers, direct debits, refunds; 18). Full mapping: [`eval/agent_map.json`](eval/agent_map.json), rules and examples: [`eval/dataset.md`](eval/dataset.md).

**Out-of-scope.** Requests from [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos): 100 from its out-of-scope class and 100 from unrelated domains (travel, cooking, small talk, ...). CLINC intents that overlap with banking (its banking and credit-card domains, exchange rates, lost phone, and a few more) are excluded. The correct route for these is `none`.

**Data splits.**

| Set | Size | Source |
|---|---|---|
| Test | 1,000 (160 per agent + 200 `none`) | Banking77 test split, CLINC150 test split |
| Dev (thresholds, choices) | 500 (80 per agent + 100 `none`) | Banking77 train split, CLINC150 validation split |
| Training pool | 9,601 | Banking77 train split minus the dev rows (and 2 texts that also appear in the test split) |

Seed 42 everywhere. No test text is used in any prompt, training step or threshold.

**Routers.**

| ID | Router | Details |
|---|---|---|
| R1 | Keyword rules | Hand-written regexes per agent, first match wins, `none` if nothing matches |
| R2 | LLM zero-shot | `qwen2.5:3b` via Ollama, agent names + one-line descriptions, JSON mode, temperature 0 ([prompt](results/prompts/R2_zero_shot_system.txt)) |
| R3 | LLM few-shot | Same + 2 training examples per agent and 2 `none` examples from CLINC train ([prompt](results/prompts/R3_few_shot_system.txt)) |
| R4 | Embedding centroid | `nomic-embed-text`, cosine to each agent's centroid, `none` below a dev-tuned threshold |
| R5 | Logistic regression | On the same embeddings, trained on 10 / 50 / all examples per intent; agent probability = sum of its intents' probabilities; `none` below a dev-tuned threshold |
| R6 | Cascade | R5 (all) answers when its top agent probability is at least 0.626 (tuned on dev); otherwise R3 decides |
| R7 | Distance gate + cascade | `none` when the cosine similarity to the nearest agent centroid (R4's score, same embedding) is below 0.726 (tuned on dev); otherwise R6. No extra model call |

An LLM reply that is not a JSON object with a known agent name counts as an error (none occurred, see below).

**Timing.** Wall-clock time of one routing call, including the HTTP call to the local Ollama server, one request at a time, after 20 warm-up requests. Measured in a separate pass on 200 random test requests, started only when the machine was idle (1-minute load average below 1.5). Embedding routers are interleaved in a shuffled order per request; the two LLM routers run in separate passes so that Ollama's prompt cache works as it would for a single fixed router prompt. Accuracy comes from the full 1,000-request runs; the LLM routes in the timing pass matched the full run on all 400 of the timed LLM requests (temperature 0 is deterministic here).

**Hardware.** Intel Core i7-1185G7 (8 threads), 31 GB RAM, no GPU. Ollama 0.18.2, Python 3.11.9. Versions and settings: [`results/environment.json`](results/environment.json).

## Results

| Router | Accuracy, all (95% CI) | Accuracy, in-scope | Macro-F1 (5 agents) | `none` recall | `none` precision | p50 latency | p95 latency | LLM calls per 1,000 requests |
|---|---|---|---|---|---|---|---|---|
| R1 keywords | 82.2% (79.9-84.4) | 79.2% | 0.831 | 94.0% | 70.9% | 0.03 ms | 0.06 ms | 0 |
| R2 LLM zero-shot | 86.4% (84.2-88.6) | 84.5% | 0.858 | 94.0% | 88.7% | 1,371 ms | 2,095 ms | 1,000 |
| R3 LLM few-shot | 85.2% (82.9-87.3) | 81.9% | 0.838 | 98.5% | 83.8% | 1,372 ms | 1,986 ms | 1,000 |
| R4 embedding centroid | 84.3% (82.1-86.5) | 81.2% | 0.818 | 96.5% | 93.7% | 36 ms | 55 ms | 0 |
| R5 logreg, 10 per intent | 84.7% (82.5-87.0) | 87.5% | 0.900 | 73.5% | 77.0% | 36 ms | 53 ms | 0 |
| R5 logreg, 50 per intent | 87.8% (85.9-89.9) | 93.2% | 0.951 | 66.0% | 81.0% | 36 ms | 58 ms | 0 |
| R5 logreg, all (9,601) | 89.7% (87.7-91.7) | 92.1% | 0.952 | 80.0% | 75.5% | 36 ms | 58 ms | 0 |
| R6 cascade (R5 -> R3) | 92.2% (90.6-93.7) | 94.9% | 0.955 | 81.5% | 94.2% | 38 ms | 1,393 ms | 222 |
| **R7 distance gate + cascade** | **94.6% (93.2-95.9)** | **94.9%** | **0.955** | 93.5% | **94.9%** | 36 ms | 1,132 ms | 75 |

- "Accuracy, all" counts `none` as a sixth route. In-scope accuracy and macro-F1 use only the 800 banking requests (a wrong `none` counts as a miss).
- 95% CI: percentile bootstrap, 1,000 resamples. Exact McNemar tests, Holm-corrected over 4 tests: R2 vs R5 (all) p = 0.014, R3 vs R5 (all) p = 0.0019, R6 vs R5 (all) p = 3.3e-5, R7 vs R6 p = 4.8e-7 (R7 right and R6 wrong on 24 requests, the reverse on 0). Details: [`results/stats.json`](results/stats.json).
- Invalid LLM outputs: 0 out of 2,500 calls (2,000 test, 500 dev), thanks to Ollama's JSON mode.
- Out-of-scope by type (`none` recall on CLINC's own out-of-scope class / on unrelated domains): R2 97% / 91%, R3 100% / 97%, R4 97% / 96%, R5 all 81% / 79%, R7 95% / 92%.
- Latency of R6 and R7 is computed per timed request from the same timing pass: R5's time, plus R3's time when the request goes to the LLM. The p95 depends on how many of the 200 timed requests needed the LLM.

**How much data does the classifier need?** With 10 examples per intent (770 in total) it is within 2 points of the LLM routers on overall accuracy (84.7% vs 85.2-86.4%) and already ahead of them in-scope (87.5% vs 81.9-84.5%). More data mostly helps in-scope accuracy; out-of-scope detection stays the weak part at every size (and does not improve steadily: 73.5%, 66.0%, 80.0%).

![R5 learning curve](results/r5_learning_curve.png)

**Where requests go.** The LLM's mistakes are spread across many agent pairs. R7's 54 mistakes are mostly between neighbouring agents (for example fee questions sent to `payments`); 13 are out-of-scope requests it still sends to an agent, mostly near-domain ones such as "please connect yourself to my main phone" -> `account`.

![Confusion matrices](results/confusion.png)

## The LangGraph demo

[`src/graph.py`](src/graph.py) wires the best router (R7, live: distance gate, then R5, then R3 only when R5 is unsure) into a small LangGraph graph: a router node, five agent nodes (stubs that answer with a template and their name) and a `none` node that asks a clarifying question. Any unknown route goes to the clarifying node. The diagram LangGraph generates for this graph is in [`results/graph.mmd`](results/graph.mmd).

```mermaid
flowchart LR
    start([request]) --> router{"router<br/>distance gate, R5 classifier,<br/>R3 LLM if unsure"}
    router --> cards[cards agent]
    router --> payments[payments agent]
    router --> topup_cash[topup_cash agent]
    router --> account[account agent]
    router --> fees_fx[fees_fx agent]
    router --> none["none: ask a<br/>clarifying question"]
```

Running the 1,000 test requests through the graph gave the same route as the router alone (from the logged R4, R5 and R3 runs) on all 1,000 requests ([`results/graph_check.json`](results/graph_check.json)).

## What surprised us

1. **The classifier beat the LLM in-scope by a wide margin** (92-95% vs 82-85%), even with only 10 examples per intent. The LLM gets the topic right but often misses the boundaries of our agent map, for example "Am I charged for a top-up?" belongs to `fees_fx`, not `topup_cash`. The classifier learns those boundaries from examples; a prompt has to spell them out.
2. **Few-shot examples made the LLM worse overall** (85.2% vs 86.4%). The two `none` examples made it refuse short in-scope requests such as "I like Mastercard better."
3. **Training on 77 intents beat training on 5 agents** by about 10 points on the dev set (0.898 vs 0.796), with the same embeddings. Each agent is a mix of very different requests; one linear boundary per agent cannot separate them, one per intent can.
4. **A probability threshold is a poor out-of-scope detector; distance is a good one.** The classifier was confidently wrong about requests from completely different domains, while the simple centroid router, which looks at distance, caught 96.5% of them. Using that distance as a gate (R7) cut the LLM calls from 22% to 7.5% and raised accuracy from 92.2% to 94.6%, because most requests the cascade sent to the LLM were off-topic ones.

## Failures and limits

Wrong routes read by hand, with examples: [`results/failures.md`](results/failures.md). The main ones:

- **Confident classifier on off-topic text.** The R6 cascade only asks the LLM when the classifier is unsure, so 35 of its 37 out-of-scope misses never reached the LLM. The distance gate (R7) fixes 24 of them; the 13 left are near-domain requests (phones, orders, "whom do you work for") that sit close to the banking agents in embedding space.
- **Agent-map boundaries.** Fee questions about top-ups or card payments, and card questions that sound like account settings, are the LLM's main confusions.
- **Label noise.** Some Banking77 labels are debatable ("The card got declined twice when I tried to use it to buy something online" is labelled `declined_transfer`), so no router can reach 100%.

Limits of this test:

- One domain (retail banking), English only, single-turn requests. Real assistants see follow-ups, mixed topics and context.
- The agent map is ours. A different grouping of the 77 intents would change every number.
- Only one LLM, a 3B model on CPU. Larger or hosted LLMs may route better, and any LLM is faster on a GPU; the embedding routers would also get faster on a GPU.
- One prompt per LLM router and one seed for the few-shot examples. Prompt work could close part of the gap.
- The classifier needs labelled examples for every intent; the LLM router needs only descriptions. With no training data, the LLM (or the keyword rules) is the only option here.
- Out-of-scope requests come from another dataset (CLINC150), so they differ in style from Banking77. Real out-of-scope traffic is often closer to the domain and harder; the distance gate helps most when out-of-scope text is clearly different, so R7's gain here is probably larger than it would be in production.
- R7 was added after reading R6's failures on the test set. Its gate threshold was tuned on the dev set only, but the idea itself came from the test set, so its 94.6% is not a fully blind result. R1-R6 were all fixed before any test run.
- Latency on one laptop; all numbers include the local HTTP call to Ollama.

## Related work

- Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020: introduces Banking77; intent detection with pretrained sentence encoders and a small classifier on top.
- Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/), EMNLP 2019: introduces CLINC150; classifiers that do well in-scope often miss out-of-scope queries.
- [semantic-router](https://github.com/aurelio-labs/semantic-router): an open-source library for embedding-based routing (similar in spirit to R4).
- Ong et al., [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665), 2024: routes between strong and weak LLMs; a different problem (which model) from the one here (which agent).
- [LangGraph](https://github.com/langchain-ai/langgraph), used for the demo graph.

## How to run

Needs Python 3.11, [Ollama](https://ollama.com) running locally, about 2.2 GB of disk for the two models.

```bash
make setup   # .venv, pinned packages, pulls qwen2.5:3b and nomic-embed-text
make data    # downloads Banking77 and CLINC150 (about 1 MB), builds eval/ sets
make run     # fits routers, runs everything; the LLM passes take about 1-2 hours on a laptop CPU and resume after interruption
make eval    # cascades (R6, R7), scores, statistical tests, charts
make test    # unit tests
```

Latency pass (on an idle machine): `.venv/bin/python -I src/run.py timing`. LangGraph demo: `.venv/bin/python -I src/graph.py`.

Code: `src/data.py` (sets), `src/routers.py` (R1-R7), `src/build.py` (fit and tune on dev), `src/run.py` (runs and timing), `src/cascade.py` (R6, R7), `src/evaluate.py` (metrics and tests), `src/charts.py`, `src/graph.py`. Per-request outputs: [`results/predictions.csv`](results/predictions.csv).

## Licence

Code: MIT, see [LICENSE](LICENSE).

Data and models (not included in this repo except where noted):

- Banking77: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), PolyAI. `eval/test.jsonl`, `eval/dev.jsonl` and `results/predictions.csv` contain Banking77 query texts under this licence.
- CLINC150: [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), Larson et al. The same files contain CLINC150 query texts under this licence.
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (`qwen2.5:3b` in Ollama): Qwen Research License (research and non-commercial use), not Apache 2.0.
- [nomic-embed-text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5): Apache 2.0.
