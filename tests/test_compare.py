"""Phase 7: the setting-selection rule in scripts/compare_centralized.py
(highest mean val macro F1; ties within one std of it -> lowest val FPR)."""

from __future__ import annotations

import importlib.util

import pytest

from pq_fedids.data.loader import PROJECT_ROOT


@pytest.fixture(scope="module")
def cc():
    spec = importlib.util.spec_from_file_location("compare_centralized", PROJECT_ROOT / "scripts" / "compare_centralized.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def item(name, f1, f1_std, fpr):
    return {"label": name, "summary": {"val": {"f1_macro": {"mean": f1, "std": f1_std}, "fpr": {"mean": fpr, "std": 0.0}}}}


def test_clear_winner_keeps_highest_f1(cc):
    a, b = item("a", 0.70, 0.005, 0.20), item("b", 0.60, 0.01, 0.01)
    chosen, ties, reason = cc.select_setting([a, b])
    assert chosen is a and ties == [a] and "no other setting" in reason


def test_tie_within_one_std_goes_to_lower_fpr(cc):
    # the XGBoost multiclass case: weighted leads by 0.0016 with std 0.0136, but FPR 0.186 vs 0.051
    weighted, unweighted = item("weighted", 0.7072, 0.0136, 0.1855), item("unweighted", 0.7056, 0.0079, 0.0511)
    chosen, ties, reason = cc.select_setting([weighted, unweighted])
    assert chosen is unweighted and len(ties) == 2 and reason.startswith("tie rule")


def test_leader_with_lowest_fpr_stays_and_threshold_uses_leader_std(cc):
    ce, focal = item("ce", 0.6273, 0.0082, 0.0528), item("focal", 0.6198, 0.0053, 0.0705)
    outside = item("cap50", 0.5221, 0.0121, 0.01)           # lowest FPR but far below: not a tie
    chosen, ties, _ = cc.select_setting([ce, focal, outside])
    assert chosen is ce and {t["label"] for t in ties} == {"ce", "focal"}
    # just outside one std of the leader is no tie, even if its own std is large
    chosen, ties, _ = cc.select_setting([item("a", 0.70, 0.01, 0.30), item("b", 0.6899, 0.05, 0.01)])
    assert chosen["label"] == "a" and len(ties) == 1


def test_single_seed_has_no_ties(cc):
    chosen, ties, _ = cc.select_setting([item("a", 0.70, None, 0.3), item("b", 0.6999, None, 0.0)])
    assert chosen["label"] == "a" and len(ties) == 1
