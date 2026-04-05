"""Tests for bidding module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.bidding import BanditArm, ThompsonSamplingBandit, UCBBandit, BidOptimizer


# --- BanditArm tests ---

def test_arm_initial_state():
    arm = BanditArm("arm1", true_ctr=0.1)
    assert arm.total_pulls == 0
    assert arm.empirical_ctr == 0.0

def test_arm_pull_records():
    import random
    arm = BanditArm("arm1", true_ctr=1.0)  # always clicks
    rng = random.Random(42)
    arm.pull(rng)
    assert arm.total_pulls == 1

def test_arm_ctr_after_pulls():
    import random
    arm = BanditArm("arm1", true_ctr=1.0)
    rng = random.Random(42)
    for _ in range(10):
        arm.pull(rng)
    assert arm.empirical_ctr == pytest.approx(1.0)

def test_arm_reset():
    arm = BanditArm("arm1", true_ctr=0.5)
    arm.successes = 5
    arm.failures = 5
    arm.reset()
    assert arm.total_pulls == 0


# --- ThompsonSamplingBandit tests ---

def test_thompson_select_arm_returns_valid():
    arms = [BanditArm(f"arm{i}", 0.05 * (i + 1)) for i in range(3)]
    bandit = ThompsonSamplingBandit(arms, rng_seed=42)
    selected = bandit.select_arm()
    assert selected in ["arm0", "arm1", "arm2"]

def test_thompson_update():
    arms = [BanditArm("a", 0.1), BanditArm("b", 0.3)]
    bandit = ThompsonSamplingBandit(arms, rng_seed=1)
    bandit.update("a", True)
    assert bandit.arms["a"].successes == 1

def test_thompson_simulation_runs():
    arms = [BanditArm(f"arm{i}", 0.05 * (i + 1)) for i in range(4)]
    bandit = ThompsonSamplingBandit(arms, rng_seed=99)
    result = bandit.run_simulation(n_rounds=500)
    assert "total_reward" in result
    assert result["total_reward"] >= 0

def test_thompson_simulation_best_arm():
    arms = [BanditArm("low", 0.05), BanditArm("high", 0.50)]
    bandit = ThompsonSamplingBandit(arms, rng_seed=7)
    result = bandit.run_simulation(n_rounds=1000)
    # High arm should get most pulls
    assert result["arm_pulls"].get("high", 0) > result["arm_pulls"].get("low", 0)

def test_thompson_regret_bounded():
    arms = [BanditArm("a", 0.1), BanditArm("b", 0.5), BanditArm("c", 0.3)]
    bandit = ThompsonSamplingBandit(arms, rng_seed=42)
    result = bandit.run_simulation(n_rounds=1000)
    # Regret should be well below worst case (all pulls on lowest arm)
    worst_case_regret = 1000 * (0.5 - 0.1)
    assert result["total_regret"] < worst_case_regret


# --- UCBBandit tests ---

def test_ucb_select_unvisited_arm():
    arms = [BanditArm("a", 0.2), BanditArm("b", 0.4)]
    ucb = UCBBandit(arms)
    # First call should return an unvisited arm
    selected = ucb.select_arm()
    assert selected in ["a", "b"]

def test_ucb_update_increments_rounds():
    arms = [BanditArm("a", 0.2)]
    ucb = UCBBandit(arms)
    ucb.update("a", True)
    assert ucb.total_rounds == 1

def test_ucb_explores_all_arms():
    arms = [BanditArm(f"arm{i}", 0.1) for i in range(3)]
    ucb = UCBBandit(arms)
    selected = set()
    for _ in range(10):
        arm_id = ucb.select_arm()
        ucb.update(arm_id, False)
        selected.add(arm_id)
    assert len(selected) == 3


# --- BidOptimizer tests ---

def test_bid_optimizer_optimal_bid():
    opt = BidOptimizer(target_cpa=10.0)
    bid = opt.compute_optimal_bid(predicted_ctr=0.05, predicted_cvr=0.1)
    assert bid == pytest.approx(0.05, abs=0.01)

def test_bid_optimizer_zero_ctr():
    opt = BidOptimizer(target_cpa=10.0)
    assert opt.compute_optimal_bid(0.0, 0.1) == 0.0

def test_bid_shading():
    opt = BidOptimizer()
    bid = 1.0
    shaded = opt.bid_shade(bid, win_rate_estimate=0.5)
    assert shaded < bid

def test_bid_optimizer_record_impression():
    opt = BidOptimizer(target_cpa=10.0, budget=100.0)
    opt.record_impression(bid=2.0, clearing_price=1.5, clicked=True, converted=True)
    assert opt.impressions == 1
    assert opt.clicks == 1
    assert opt.conversions == 1

def test_bid_optimizer_budget_remaining():
    opt = BidOptimizer(budget=100.0)
    opt.record_impression(bid=5.0, clearing_price=3.0, clicked=False, converted=False)
    assert opt.budget_remaining() == pytest.approx(97.0)

def test_bid_optimizer_ctr():
    opt = BidOptimizer()
    opt.record_impression(1.0, 0.5, True, False)
    opt.record_impression(1.0, 0.5, False, False)
    assert opt.ctr == pytest.approx(0.5)

def test_bid_optimizer_performance_summary():
    opt = BidOptimizer()
    summary = opt.performance_summary()
    assert "impressions" in summary
    assert "ctr" in summary
