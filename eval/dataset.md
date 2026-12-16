# Test set and dev set

Built by `src/data.py` with seed 42. The files in this folder are the fixed, versioned sets used for every router.

| File | Rows | What |
|---|---|---|
| `agent_map.json` | 77 intents | Banking77 intent -> agent, the rules used, the agent descriptions shown to the LLM routers, and the CLINC150 intents left out |
| `test.jsonl` | 1,000 | 800 in-scope (160 per agent) from the Banking77 **test** split + 200 out-of-scope from the CLINC150 **test** split |
| `dev.jsonl` | 500 | 400 in-scope (80 per agent) from the Banking77 **train** split + 100 out-of-scope from the CLINC150 **validation** split |

Each row: `id`, `text`, `route` (the correct agent or `none`), `intent` (original dataset label), `source`, `source_row`, and for out-of-scope rows `oos_type`.

## Sources and licences

- **Banking77** (`PolyAI/banking77` on Hugging Face), 13,083 customer-service queries in 77 intents. Licence: CC BY 4.0. Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020.
- **CLINC150** (`clinc/clinc_oos`, "plus" configuration), 150 intents in 10 domains plus an out-of-scope class. Licence: CC BY 3.0. Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP 2019.

`test.jsonl` and `dev.jsonl` store query texts from both datasets under their original licences.

## The five agents

The 77 Banking77 intents are grouped into five specialist agents. Rules are applied in this order; the first one that matches decides:

1. **fees_fx** (13 intents): fees, charges, exchange rates, supported currencies. Example: `card_payment_fee_charged`, `exchange_rate`.
2. **topup_cash** (14): top-ups, cash and cheque deposits, cash withdrawals, ATMs. Example: `top_up_failed`, `declined_cash_withdrawal`.
3. **account** (10): identity checks, personal details, app passcode, lost phone, age and country eligibility, closing the account. Example: `verify_my_identity`, `terminate_account`.
4. **cards** (22): the card itself: ordering, delivery, activation, PIN, card not working, lost or stolen card, virtual and disposable cards, Apple Pay / Google Pay, card networks, where a card is accepted. Example: `card_arrival`, `pin_blocked`.
5. **payments** (18): status and problems of card payments, transfers, direct debits and refunds. Example: `pending_transfer`, `request_refund`.

Some intents sit near a boundary (for example `card_payment_fee_charged` is about a card payment, but rule 1 puts every fee question with `fees_fx`; `card_swallowed` happens at an ATM, but it is about the card). The full list is in `agent_map.json`. Routers are scored against this mapping, so part of every router's error comes from these boundary choices, not only from misunderstanding the request.

## Out-of-scope requests (route `none`)

- 100 from the CLINC150 `oos` class: queries the CLINC authors collected as not matching any of their 150 intents.
- 100 from CLINC150 in-scope intents in unrelated domains (travel, cooking, small talk, home, car, work, utilities).

CLINC150 intents that overlap with banking, cards, payments or account questions are left out of the second group, because one of the five agents could reasonably take them: the whole banking and credit-card domains, plus `exchange_rate`, `travel_notification`, `direct_deposit`, `payday`, `income`, `taxes`, `w2`, `rollover_401k`, `insurance`, `insurance_change`, `find_phone`, `user_name`, `change_user_name`, and context-dependent replies (`yes`, `no`, `maybe`, `cancel`, `repeat`). The CLINC `oos` class is used as published; a few of its queries may still touch money topics.

## Sampling

- In-scope: for each agent, the requests are spread as evenly as possible over that agent's intents (for example 160 / 22 intents for `cards` = 7 or 8 per intent).
- Out-of-scope: uniform random sample from each pool.
- Everything is shuffled once with seed 42.

## Leakage rules

- Test rows come only from test splits; dev rows only from Banking77 train and CLINC150 validation.
- The training pool (used to fit R4 and R5 and to pick the R3 few-shot examples) is Banking77 train minus the dev rows. Banking77 repeats 2 texts across its train and test splits; they are removed from the training pool.
- The few-shot `none` examples come from the CLINC150 train `oos` class.
- No test text is used in any prompt, training step or threshold choice.
