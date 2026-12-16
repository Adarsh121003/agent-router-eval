# Failures read by hand

All examples are from the test set (`results/predictions.csv` has every route for every router). IDs refer to `eval/test.jsonl`.

## 1. The cascade's biggest leak: confident classifier, clearly off-topic request

R6 sends 37 of the 200 out-of-scope requests to a real agent. In 35 of the 37, R5 was confident enough (top agent probability at least 0.626) that the LLM was never asked; the other 2 were sent to the LLM, which also picked an agent. On 34 of the 37, the few-shot LLM alone (R3) would have said `none`.

| ID | Request | R6 (via R5) | R2 | R3 |
|---|---|---|---|---|
| t0103 | when will tofu expire if i keep it in the freezer | cards | none | none |
| t0955 | where will the next olympics be hosted | account | none | none |
| t0610 | i must get a hotel in phoenix near chase field from january 4th to the 8th | cards | none | none |
| t0930 | tell me what's on my calendar for march 22nd | cards | none | none |
| t0460 | what's my boss' home address | account | none | none |

Why: R5 is trained only on banking requests. Logistic regression probabilities are not calibrated far from the training data, so a request about tofu can still get a high "cards" probability. The threshold on that probability catches borderline banking requests, but not requests from a different world.

**Follow-up (R7).** A distance gate in front of the cascade (route `none` when the request's similarity to the nearest agent centroid is below 0.726, tuned on dev) fixes 24 of these 37 and breaks no in-scope request. The 13 that remain are near-domain requests:

| ID | Request | R7 |
|---|---|---|
| t0279 | please connect yourself to my main phone | account |
| t0176 | how do i make my android phone more secure | account |
| t0486 | when will i get my order | cards |
| t0298 | what is the current price of tsla | fees_fx |
| t0706 | whom do you work for | payments |

"Phone" sits close to the `account` agent (lost phone, passcode), "order" close to `cards` (ordering a card), and a stock price close to exchange rates. A distance gate cannot separate these; only a model that reads the request (the LLM) or out-of-scope training examples could.

## 2. LLM: fee questions sent to the topic instead of the fee agent

R2's most common in-scope confusion is `fees_fx` -> `topup_cash` (12 of 160) and `fees_fx` -> `payments` (8).

| ID | Request | Correct | R2 | R6 |
|---|---|---|---|---|
| t0024 | If I use a European bank card for top up, Do I get charged? | fees_fx | topup_cash | fees_fx |
| t0070 | If I make a top-up are there charges applied? | fees_fx | topup_cash | fees_fx |
| t0121 | Why was I charged for card payment? | fees_fx | payments | fees_fx |

Why: the agent map says "every fee question goes to fees_fx", and the `fees_fx` description in the prompt does say "fees on payments, transfers, top-ups and cash withdrawals". Still, the LLM follows the topic word ("top up", "card payment"). The classifier learned the rule from examples. A prompt with an explicit tie-break rule ("any question about a fee goes to fees_fx, whatever it is about") may fix this; it was not tried.

## 3. LLM: card questions sent to the account agent

`cards` -> `account` happens 10 times for R2.

| ID | Request | Correct | R2 | R6 |
|---|---|---|---|---|
| t0177 | Is the bank the only place I can change my PIN> | cards | account | cards |
| t0631 | Would it be possible to get another card? | cards | account | cards |
| t0645 | Can I receive a new card while I am in China? | cards | account | cards |

Why: "change my PIN" and "another card" sound like account settings in plain English. This is a boundary in our agent map, not a clear model mistake.

## 4. Few-shot made the LLM refuse more in-scope requests

R3 (few-shot, including 2 `none` examples) catches more out-of-scope requests than R2 (98.5% vs 94.0%) but wrongly says `none` on 14 in-scope requests that R2 routed correctly.

| ID | Request | Correct | R3 |
|---|---|---|---|
| t0007 | I like Mastercard better. | cards | none |
| t0068 | Are there any ATM machines near me? | topup_cash | none |
| t0117 | Do you know if there is a tracking number for the new card you sent me? | cards | none |
| t0116 | How do I use the app if I don't have my phone with me? | account | none |

Why: short or chatty requests look like the `none` examples. Net effect: R3 is 1.2 points less accurate than R2 overall. With 2 examples per route the choice of examples matters a lot; only one seed was tried.

## 5. Dataset label noise and real ambiguity

Some "errors" are arguable or caused by the Banking77 label, not by the router:

| ID | Request | Banking77 intent -> our route | R6 |
|---|---|---|---|
| t0022 | The card got declined twice when I tried to use it to buy something online yesterday. | declined_transfer -> payments | cards |
| t0880 | What's the deal with no cryptocurrency on your app? | beneficiary_not_allowed -> payments | none |
| t0394 | I think my identity has been stolen, can you check on unauthorized charges? | compromised_card -> cards | account |
| t0446 | How do I cancel my card? There are charges on my account that I didn't make. | cash_withdrawal_not_recognised -> topup_cash | account |

t0022 is a declined card payment, not a transfer. t0880 is about supported currencies. t0394 and t0446 mention two topics. No router can be "right" on these against a single label, so the accuracy numbers have a small noise floor.

## 6. Keyword rules: high `none` recall, low precision

R1 says `none` whenever no keyword matches, so it catches 94% of out-of-scope requests but also refuses many real ones (`none` precision 70.9%): every in-scope request phrased without a listed keyword falls through.

## 7. Invalid LLM outputs: none

With Ollama's JSON mode, temperature 0, all 2,000 test calls and 500 dev calls returned a valid `{"agent": ...}` with a known agent name. Invalid outputs would have been counted as errors. Without JSON mode this number would likely not be zero; that was not measured.
