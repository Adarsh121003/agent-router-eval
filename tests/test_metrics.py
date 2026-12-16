import numpy as np
import pytest

from metrics import bootstrap_ci, holm, macro_f1_agents, mcnemar_exact, percentile_ms, summarize


def test_summarize_counts_none_and_invalid():
    gold = ["cards", "cards", "payments", "none", "none"]
    pred = ["cards", "none", "invalid", "none", "fees_fx"]
    s = summarize(pred, gold)
    assert s["accuracy_all"] == pytest.approx(2 / 5)
    assert s["accuracy_in_scope"] == pytest.approx(1 / 3)
    assert s["none_precision"] == pytest.approx(1 / 2)
    assert s["none_recall"] == pytest.approx(1 / 2)
    assert s["oos_sent_to_agent"] == pytest.approx(1 / 2)
    assert s["in_scope_refused"] == pytest.approx(1 / 3)
    assert s["invalid"] == 1


def test_macro_f1_perfect_and_ignores_oos_rows():
    gold = ["cards", "payments", "topup_cash", "account", "fees_fx", "none"]
    pred = ["cards", "payments", "topup_cash", "account", "fees_fx", "cards"]
    # The out-of-scope row is excluded, so the agents are all perfect.
    assert macro_f1_agents(pred, gold) == pytest.approx(1.0)


def test_macro_f1_missing_agent_scores_zero_for_it():
    gold = ["cards", "payments", "topup_cash", "account", "fees_fx"]
    pred = ["cards", "payments", "topup_cash", "account", "none"]
    assert macro_f1_agents(pred, gold) == pytest.approx(4 / 5)


def test_percentile_ms():
    assert percentile_ms([0.001, 0.002, 0.003], 50) == pytest.approx(2.0)


def test_bootstrap_ci_contains_mean_and_is_seeded():
    x = np.array([1] * 80 + [0] * 20)
    lo, hi = bootstrap_ci(x)
    assert lo < 0.8 < hi
    assert (lo, hi) == bootstrap_ci(x)


def test_mcnemar_exact():
    a = np.array([1, 1, 1, 1, 1, 0, 1, 0])
    b = np.array([0, 0, 0, 0, 0, 0, 1, 0])
    r = mcnemar_exact(a, b)
    assert r["only_a_correct"] == 5 and r["only_b_correct"] == 0
    assert r["p_value"] == pytest.approx(2 * 0.5**5)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
