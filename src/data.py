"""Build the agent map, the fixed test set, the dev set and the training pool.

Inputs (downloaded by `make data` into data/raw/):
  Banking77 (PolyAI/banking77, CC BY 4.0): train and test parquet files.
  CLINC150 "plus" (clinc/clinc_oos, CC BY 3.0): train, validation and test parquet files.

Outputs:
  eval/agent_map.json   77 Banking77 intents -> 5 agents, plus agent descriptions
  eval/test.jsonl       1,000 requests (800 in-scope, 200 out-of-scope), seed 42
  eval/dev.jsonl        500 requests (400 in-scope from Banking77 train, 100 from CLINC validation)
  data/train_pool.jsonl Banking77 train minus dev items (used to fit routers and pick few-shot examples)
  data/clinc_train_oos.jsonl  CLINC train out-of-scope requests (used only for few-shot "none" examples)
"""

from __future__ import annotations

import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import pandas as pd

from common import AGENTS, DATA, EVAL, NONE, RAW, SEED, write_json, write_jsonl

N_TEST_PER_AGENT = 160
N_TEST_OOS = 100  # CLINC "oos" label
N_TEST_UNRELATED = 100  # CLINC in-scope intents from unrelated domains
N_DEV_PER_AGENT = 80
N_DEV_OOS = 50
N_DEV_UNRELATED = 50

# Rules, applied in this order; the first rule that matches decides the agent.
# 1. fees_fx    : the request is about a fee, a charge, an exchange rate or which currencies are supported.
# 2. topup_cash : the request is about topping up the account, cash deposits, cash withdrawals or ATMs
#                 (unless rule 1 applies).
# 3. account    : identity checks, personal details, app passcode, lost phone, eligibility (age, country)
#                 and closing the account.
# 4. cards      : the card itself: ordering, delivery, activation, PIN, card not working, lost or stolen
#                 card, virtual and disposable cards, card networks and where a card is accepted.
# 5. payments   : status and problems of card payments, transfers, direct debits and refunds.
AGENT_INTENTS: dict[str, list[str]] = {
    "fees_fx": [
        "card_payment_fee_charged",
        "card_payment_wrong_exchange_rate",
        "cash_withdrawal_charge",
        "exchange_charge",
        "exchange_rate",
        "exchange_via_app",
        "extra_charge_on_statement",
        "fiat_currency_support",
        "supported_cards_and_currencies",
        "top_up_by_bank_transfer_charge",
        "top_up_by_card_charge",
        "transfer_fee_charged",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "topup_cash": [
        "atm_support",
        "automatic_top_up",
        "balance_not_updated_after_cheque_or_cash_deposit",
        "cash_withdrawal_not_recognised",
        "declined_cash_withdrawal",
        "pending_cash_withdrawal",
        "pending_top_up",
        "top_up_by_cash_or_cheque",
        "top_up_failed",
        "top_up_limits",
        "top_up_reverted",
        "topping_up_by_card",
        "verify_top_up",
        "wrong_amount_of_cash_received",
    ],
    "account": [
        "age_limit",
        "country_support",
        "edit_personal_details",
        "lost_or_stolen_phone",
        "passcode_forgotten",
        "terminate_account",
        "unable_to_verify_identity",
        "verify_my_identity",
        "verify_source_of_funds",
        "why_verify_identity",
    ],
    "cards": [
        "activate_my_card",
        "apple_pay_or_google_pay",
        "card_about_to_expire",
        "card_acceptance",
        "card_arrival",
        "card_delivery_estimate",
        "card_linking",
        "card_not_working",
        "card_swallowed",
        "change_pin",
        "compromised_card",
        "contactless_not_working",
        "disposable_card_limits",
        "get_disposable_virtual_card",
        "get_physical_card",
        "getting_spare_card",
        "getting_virtual_card",
        "lost_or_stolen_card",
        "order_physical_card",
        "pin_blocked",
        "virtual_card_not_working",
        "visa_or_mastercard",
    ],
    "payments": [
        "balance_not_updated_after_bank_transfer",
        "beneficiary_not_allowed",
        "cancel_transfer",
        "card_payment_not_recognised",
        "declined_card_payment",
        "declined_transfer",
        "direct_debit_payment_not_recognised",
        "failed_transfer",
        "pending_card_payment",
        "pending_transfer",
        "receiving_money",
        "Refund_not_showing_up",
        "request_refund",
        "reverted_card_payment?",
        "transaction_charged_twice",
        "transfer_into_account",
        "transfer_not_received_by_recipient",
        "transfer_timing",
    ],
}

AGENT_DESCRIPTIONS: dict[str, str] = {
    "cards": "The bank card itself: ordering, delivery, activation, PIN, card not working, lost or stolen "
    "card, virtual and disposable cards, Apple Pay / Google Pay, Visa or Mastercard, where the card is accepted.",
    "payments": "Card payments, bank transfers, direct debits and refunds: pending, declined, failed, cancelled "
    "or unrecognised payments, money not arrived, charged twice, receiving money.",
    "topup_cash": "Topping up the account (by card, bank transfer, cash or cheque, automatic top-up, limits, "
    "failed or pending top-ups), cash withdrawals and ATMs.",
    "account": "Account and identity: verifying identity, source of funds, editing personal details, app "
    "passcode, lost phone, age and country eligibility, closing the account.",
    "fees_fx": "Fees, charges and exchange rates: fees on payments, transfers, top-ups and cash withdrawals, "
    "exchange rates, currency exchange in the app, supported currencies.",
}

# CLINC150 intents that overlap with personal banking, cards, payments or account questions.
# They are left out of the "unrelated domain" out-of-scope pool, because some of them could
# reasonably go to one of the five agents. Generic context-dependent replies (yes, no, cancel)
# are left out for the same reason.
CLINC_EXCLUDED = {
    # banking domain
    "account_blocked", "balance", "bill_balance", "bill_due", "freeze_account", "interest_rate",
    "min_payment", "order_checks", "pay_bill", "pin_change", "report_fraud", "routing",
    "spending_history", "transactions", "transfer",
    # credit cards domain
    "apr", "application_status", "card_declined", "credit_limit", "credit_limit_change", "credit_score",
    "damaged_card", "expiration_date", "improve_credit_score", "international_fees", "new_card",
    "redeem_rewards", "replacement_card_duration", "report_lost_card", "rewards_balance",
    # other money or account related intents
    "exchange_rate", "travel_notification", "direct_deposit", "payday", "income", "taxes", "w2",
    "rollover_401k", "insurance", "insurance_change", "find_phone", "user_name", "change_user_name",
    # context-dependent replies
    "yes", "no", "maybe", "cancel", "repeat",
}


def clinc_intent_names(readme: Path) -> list[str]:
    """Read the ClassLabel names from the CLINC dataset card (index order)."""
    text = readme.read_text(encoding="utf-8")
    block = text.split("class_label:", 1)[1].split("splits:", 1)[0]
    pairs = re.findall(r"'(\d+)':\s*'?([A-Za-z0-9_]+)'?", block)
    names = [n for _, n in sorted(pairs, key=lambda p: int(p[0]))]
    assert len(names) == 151, len(names)
    return names


def banking_intent_names(readme: Path) -> list[str]:
    text = readme.read_text(encoding="utf-8")
    block = text.split("class_label:", 1)[1].split("splits:", 1)[0]
    pairs = re.findall(r"'(\d+)':\s*(\S+)", block)
    names = [n.strip("'") for _, n in sorted(pairs, key=lambda p: int(p[0]))]
    assert len(names) == 77, len(names)
    return names


def intent_to_agent() -> dict[str, str]:
    m = {i: a for a, intents in AGENT_INTENTS.items() for i in intents}
    assert len(m) == 77
    return m


def sample_balanced(rows: list[dict], n_per_agent: int, rng: random.Random) -> list[dict]:
    """n_per_agent rows per agent, spread as evenly as possible over the agent's intents."""
    out = []
    by_agent_intent: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_agent_intent[r["route"]][r["intent"]].append(r)
    for agent in AGENTS:
        intents = sorted(by_agent_intent[agent])
        base, extra = divmod(n_per_agent, len(intents))
        bonus = set(rng.sample(intents, extra))
        for intent in intents:
            k = base + (1 if intent in bonus else 0)
            out.extend(rng.sample(by_agent_intent[agent][intent], k))
    return out


def main() -> None:
    rng = random.Random(SEED)
    b_names = banking_intent_names(RAW / "banking77" / "README.md")
    c_names = clinc_intent_names(RAW / "clinc_oos" / "README.md")
    i2a = intent_to_agent()
    assert set(b_names) == set(i2a), set(b_names) ^ set(i2a)

    def banking_rows(split: str) -> list[dict]:
        df = pd.read_parquet(RAW / "banking77" / f"{split}.parquet")
        rows = []
        for idx, (text, label) in enumerate(zip(df["text"], df["label"])):
            intent = b_names[int(label)]
            rows.append({"source": f"banking77/{split}", "source_row": idx, "text": text.strip(),
                         "intent": intent, "route": i2a[intent]})
        return rows

    def clinc_rows(split: str) -> list[dict]:
        df = pd.read_parquet(RAW / "clinc_oos" / f"{split}.parquet")
        return [{"source": f"clinc150/{split}", "source_row": idx, "text": text.strip(),
                 "intent": c_names[int(label)], "route": NONE}
                for idx, (text, label) in enumerate(zip(df["text"], df["intent"]))]

    def clinc_oos_split(rows: list[dict], n_oos: int, n_unrelated: int) -> list[dict]:
        oos = [r for r in rows if r["intent"] == "oos"]
        unrelated = [r for r in rows if r["intent"] != "oos" and r["intent"] not in CLINC_EXCLUDED]
        picked_oos = [dict(r, oos_type="clinc_oos") for r in rng.sample(oos, n_oos)]
        picked_unrel = [dict(r, oos_type="unrelated_domain") for r in rng.sample(unrelated, n_unrelated)]
        return picked_oos + picked_unrel

    # Test set: Banking77 test split + CLINC test split.
    test = sample_balanced(banking_rows("test"), N_TEST_PER_AGENT, rng)
    test += clinc_oos_split(clinc_rows("test"), N_TEST_OOS, N_TEST_UNRELATED)
    rng.shuffle(test)
    for k, r in enumerate(test):
        r["id"] = f"t{k:04d}"

    # Dev set: Banking77 train split + CLINC validation split. Train pool = Banking77 train minus dev.
    b_train = banking_rows("train")
    dev = sample_balanced(b_train, N_DEV_PER_AGENT, rng)
    dev_keys = {r["source_row"] for r in dev}
    train_pool = [r for r in b_train if r["source_row"] not in dev_keys]
    dev += clinc_oos_split(clinc_rows("validation"), N_DEV_OOS, N_DEV_UNRELATED)
    rng.shuffle(dev)
    for k, r in enumerate(dev):
        r["id"] = f"d{k:04d}"

    # Leakage checks: no test text appears in dev or in the training pool.
    # Banking77 repeats a few texts across its train and test splits; drop those from the pool.
    test_texts = {r["text"].lower() for r in test}
    overlap_pool = sum(r["text"].lower() in test_texts for r in train_pool)
    train_pool = [r for r in train_pool if r["text"].lower() not in test_texts]
    overlap_dev = sum(r["text"].lower() in test_texts for r in dev)

    clinc_train_oos = [r for r in clinc_rows("train") if r["intent"] == "oos"]

    write_jsonl(EVAL / "test.jsonl", test)
    write_jsonl(EVAL / "dev.jsonl", dev)
    write_jsonl(DATA / "train_pool.jsonl", train_pool)
    write_jsonl(DATA / "clinc_train_oos.jsonl", clinc_train_oos)
    write_json(EVAL / "agent_map.json", {
        "rules_in_order": [
            "fees_fx: fees, charges, exchange rates, supported currencies",
            "topup_cash: top-ups, cash deposits, cash withdrawals, ATMs",
            "account: identity, personal details, passcode, lost phone, eligibility, closing the account",
            "cards: the card itself (order, delivery, activation, PIN, not working, lost, virtual, accepted where)",
            "payments: card payments, transfers, direct debits, refunds",
        ],
        "descriptions": AGENT_DESCRIPTIONS,
        "intents": AGENT_INTENTS,
        "clinc_excluded_intents": sorted(CLINC_EXCLUDED),
    })

    def counts(rows: list[dict]) -> dict:
        c: dict[str, int] = defaultdict(int)
        for r in rows:
            c[r["route"]] += 1
        return dict(sorted(c.items()))

    print(f"test: {len(test)} {counts(test)}")
    print(f"dev: {len(dev)} {counts(dev)}")
    print(f"train pool: {len(train_pool)} {counts(train_pool)}")
    print(f"clinc train oos (few-shot pool only): {len(clinc_train_oos)}")
    print(f"exact-text overlap with test: train pool {overlap_pool} (removed), dev {overlap_dev}")


if __name__ == "__main__":
    main()
