"""
Bidding Optimization — contextual bandit and bid optimization algorithms.

Implements Thompson Sampling, UCB, and epsilon-greedy bandit algorithms
for real-time bidding (RTB) and campaign optimization.
Uses only Python stdlib.
"""

from __future__ import annotations
import math
import random
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


class BanditArm:
    """Represents a single arm in a multi-armed bandit (e.g., an ad creative or targeting segment)."""

    def __init__(self, arm_id: str, true_ctr: float = 0.05):
        self.arm_id = arm_id
        self.true_ctr = true_ctr  # ground truth CTR for simulation
        self.successes = 0
        self.failures = 0

    @property
    def total_pulls(self) -> int:
        return self.successes + self.failures

    @property
    def empirical_ctr(self) -> float:
        if self.total_pulls == 0:
            return 0.0
        return self.successes / self.total_pulls

    def pull(self, rng: Optional[random.Random] = None) -> bool:
        """Simulate pulling this arm — returns True for conversion (click)."""
        r = rng or random
        clicked = r.random() < self.true_ctr
        if clicked:
            self.successes += 1
        else:
            self.failures += 1
        return clicked

    def reset(self) -> None:
        self.successes = 0
        self.failures = 0


class ThompsonSamplingBandit:
    """
    Thompson Sampling bandit using Beta-Bernoulli conjugate model.

    Optimal for CTR optimization in ad campaign targeting.
    """

    def __init__(self, arms: List[BanditArm], rng_seed: Optional[int] = None):
        self.arms = {arm.arm_id: arm for arm in arms}
        self.rng = random.Random(rng_seed)

    def select_arm(self) -> str:
        """Select the arm with the highest sampled Beta(alpha, beta) value."""
        best_arm = None
        best_sample = -1.0
        for arm_id, arm in self.arms.items():
            alpha = arm.successes + 1
            beta = arm.failures + 1
            # Sample from Beta distribution using gamma ratio trick
            g1 = self._sample_gamma(alpha)
            g2 = self._sample_gamma(beta)
            sample = g1 / (g1 + g2) if (g1 + g2) > 0 else 0.5
            if sample > best_sample:
                best_sample = sample
                best_arm = arm_id
        return best_arm

    def _sample_gamma(self, shape: float) -> float:
        """Sample from Gamma(shape, 1) using Marsaglia-Tsang method approximation."""
        return self.rng.gammavariate(shape, 1.0)

    def update(self, arm_id: str, reward: bool) -> None:
        """Update arm statistics with observed reward."""
        arm = self.arms[arm_id]
        if reward:
            arm.successes += 1
        else:
            arm.failures += 1

    def run_simulation(self, n_rounds: int = 1000) -> Dict[str, any]:
        """Run a full bandit simulation and return performance metrics."""
        total_reward = 0
        arm_pulls: Dict[str, int] = defaultdict(int)

        for _ in range(n_rounds):
            selected = self.select_arm()
            arm = self.arms[selected]
            reward = self.rng.random() < arm.true_ctr
            self.update(selected, reward)
            if reward:
                total_reward += 1
            arm_pulls[selected] += 1

        best_arm = max(self.arms.values(), key=lambda a: a.true_ctr)
        regret = n_rounds * best_arm.true_ctr - total_reward

        return {
            "total_reward": total_reward,
            "total_regret": regret,
            "arm_pulls": dict(arm_pulls),
            "ctr_achieved": total_reward / n_rounds,
            "best_arm_id": best_arm.arm_id,
        }


class UCBBandit:
    """
    Upper Confidence Bound (UCB1) bandit algorithm.
    """

    def __init__(self, arms: List[BanditArm], confidence: float = 2.0):
        self.arms = {arm.arm_id: arm for arm in arms}
        self.confidence = confidence
        self.total_rounds = 0

    def select_arm(self) -> str:
        """Select arm with highest UCB score."""
        # Pull each arm at least once
        for arm_id, arm in self.arms.items():
            if arm.total_pulls == 0:
                return arm_id

        best_arm = None
        best_ucb = -float("inf")
        for arm_id, arm in self.arms.items():
            exploitation = arm.empirical_ctr
            exploration = math.sqrt(self.confidence * math.log(self.total_rounds + 1) / arm.total_pulls)
            ucb = exploitation + exploration
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = arm_id
        return best_arm

    def update(self, arm_id: str, reward: bool) -> None:
        arm = self.arms[arm_id]
        if reward:
            arm.successes += 1
        else:
            arm.failures += 1
        self.total_rounds += 1


class BidOptimizer:
    """
    Bid landscape prediction and bid optimization for RTB.
    """

    def __init__(self, target_cpa: float = 10.0, budget: float = 1000.0):
        self.target_cpa = target_cpa
        self.budget = budget
        self.impressions = 0
        self.clicks = 0
        self.conversions = 0
        self.spend = 0.0

    def compute_optimal_bid(self, predicted_ctr: float, predicted_cvr: float) -> float:
        """
        Compute optimal bid price given predicted CTR and conversion rate.
        Uses Expected Value bidding: bid = target_CPA * CVR * CTR
        """
        if predicted_ctr <= 0 or predicted_cvr <= 0:
            return 0.0
        expected_value = self.target_cpa * predicted_cvr * predicted_ctr
        return round(expected_value, 4)

    def bid_shade(self, bid: float, win_rate_estimate: float = 0.5) -> float:
        """
        Apply bid shading — reduce bid to approach true clearing price.
        win_rate_estimate in [0, 1]: probability of winning at this bid.
        """
        shade_factor = 1.0 - (1.0 - win_rate_estimate) * 0.3
        return round(bid * shade_factor, 4)

    def record_impression(self, bid: float, clearing_price: float, clicked: bool, converted: bool) -> None:
        """Record a single auction outcome."""
        if bid >= clearing_price:
            self.impressions += 1
            self.spend += clearing_price
            if clicked:
                self.clicks += 1
            if converted:
                self.conversions += 1

    @property
    def actual_cpa(self) -> float:
        if self.conversions == 0:
            return float("inf")
        return self.spend / self.conversions

    @property
    def ctr(self) -> float:
        if self.impressions == 0:
            return 0.0
        return self.clicks / self.impressions

    def budget_remaining(self) -> float:
        return max(0.0, self.budget - self.spend)

    def performance_summary(self) -> Dict[str, float]:
        return {
            "impressions": self.impressions,
            "clicks": self.clicks,
            "conversions": self.conversions,
            "spend": round(self.spend, 2),
            "ctr": round(self.ctr, 4),
            "actual_cpa": round(self.actual_cpa, 2) if self.conversions > 0 else -1.0,
            "budget_remaining": round(self.budget_remaining(), 2),
        }
