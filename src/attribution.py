"""
Causal Attribution — multi-touch attribution and incrementality testing.

Implements Shapley value attribution, last-touch, first-touch, linear,
and time-decay models for ad-tech causal attribution analysis.
Uses only Python stdlib.
"""

from __future__ import annotations
import math
import itertools
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


class TouchPoint:
    """Represents a single ad exposure touchpoint in a customer journey."""

    def __init__(self, channel: str, timestamp: float, cost: float = 0.0):
        self.channel = channel
        self.timestamp = timestamp
        self.cost = cost

    def __repr__(self) -> str:
        return f"TouchPoint({self.channel}, t={self.timestamp})"


class CustomerJourney:
    """Represents a customer's full journey from first touch to conversion."""

    def __init__(self, journey_id: str, touchpoints: List[TouchPoint], converted: bool = False, revenue: float = 0.0):
        self.journey_id = journey_id
        self.touchpoints = sorted(touchpoints, key=lambda t: t.timestamp)
        self.converted = converted
        self.revenue = revenue

    @property
    def channels(self) -> List[str]:
        return [tp.channel for tp in self.touchpoints]

    @property
    def unique_channels(self) -> List[str]:
        seen = []
        for ch in self.channels:
            if ch not in seen:
                seen.append(ch)
        return seen

    def __len__(self) -> int:
        return len(self.touchpoints)


class AttributionModel:
    """Base attribution model."""

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        raise NotImplementedError


class LastTouchAttribution(AttributionModel):
    """Assigns 100% of credit to the last touchpoint."""

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        if not journey.touchpoints or not journey.converted:
            return {ch: 0.0 for ch in journey.unique_channels}
        last_channel = journey.touchpoints[-1].channel
        return {ch: (1.0 if ch == last_channel else 0.0) for ch in journey.unique_channels}


class FirstTouchAttribution(AttributionModel):
    """Assigns 100% of credit to the first touchpoint."""

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        if not journey.touchpoints or not journey.converted:
            return {ch: 0.0 for ch in journey.unique_channels}
        first_channel = journey.touchpoints[0].channel
        return {ch: (1.0 if ch == first_channel else 0.0) for ch in journey.unique_channels}


class LinearAttribution(AttributionModel):
    """Assigns equal credit to all touchpoints."""

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        if not journey.touchpoints or not journey.converted:
            return {ch: 0.0 for ch in journey.unique_channels}
        n = len(journey.touchpoints)
        credits: Dict[str, float] = defaultdict(float)
        for tp in journey.touchpoints:
            credits[tp.channel] += 1.0 / n
        return dict(credits)


class TimeDecayAttribution(AttributionModel):
    """
    Time-decay attribution — touchpoints closer to conversion get more credit.
    Uses exponential decay with configurable half-life.
    """

    def __init__(self, half_life: float = 7.0):
        self.half_life = half_life

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        if not journey.touchpoints or not journey.converted:
            return {ch: 0.0 for ch in journey.unique_channels}

        last_time = journey.touchpoints[-1].timestamp
        raw_weights: List[Tuple[str, float]] = []

        for tp in journey.touchpoints:
            days_before = last_time - tp.timestamp
            weight = 2 ** (-days_before / self.half_life)
            raw_weights.append((tp.channel, weight))

        total_weight = sum(w for _, w in raw_weights)
        credits: Dict[str, float] = defaultdict(float)
        for channel, weight in raw_weights:
            credits[channel] += weight / total_weight
        return dict(credits)


class ShapleyAttribution(AttributionModel):
    """
    Shapley value attribution for causal credit allocation.

    Computes each channel's marginal contribution across all possible
    coalitions of channels. Exact computation for up to ~8 channels.
    """

    def __init__(self, conversion_model: Optional[Dict[frozenset, float]] = None):
        """
        conversion_model: dict mapping frozenset(channels) -> conversion_probability.
        If None, uses a simple additive model for demonstration.
        """
        self.conversion_model = conversion_model or {}

    def _conversion_probability(self, coalition: frozenset) -> float:
        """Get conversion probability for a coalition of channels."""
        if coalition in self.conversion_model:
            return self.conversion_model[coalition]
        # Additive fallback: assume each channel contributes equally
        return min(1.0, len(coalition) * 0.2)

    def attribute(self, journey: CustomerJourney) -> Dict[str, float]:
        if not journey.touchpoints or not journey.converted:
            return {ch: 0.0 for ch in journey.unique_channels}

        channels = journey.unique_channels
        n = len(channels)
        shapley_values: Dict[str, float] = {ch: 0.0 for ch in channels}

        for ch in channels:
            others = [c for c in channels if c != ch]
            for size in range(len(others) + 1):
                for subset in itertools.combinations(others, size):
                    coalition_without = frozenset(subset)
                    coalition_with = frozenset(subset) | {ch}
                    marginal = (
                        self._conversion_probability(coalition_with)
                        - self._conversion_probability(coalition_without)
                    )
                    weight = (
                        math.factorial(size) * math.factorial(n - size - 1)
                        / math.factorial(n)
                    )
                    shapley_values[ch] += weight * marginal

        # Normalize so values sum to 1
        total = sum(shapley_values.values())
        if total > 0:
            shapley_values = {ch: v / total for ch, v in shapley_values.items()}
        return shapley_values


def aggregate_attribution(
    journeys: List[CustomerJourney],
    model: AttributionModel,
) -> Dict[str, float]:
    """
    Aggregate channel-level attribution credits across all converting journeys.
    Returns revenue-weighted attribution per channel.
    """
    total_credits: Dict[str, float] = defaultdict(float)
    total_revenue = 0.0

    for journey in journeys:
        if not journey.converted:
            continue
        credits = model.attribute(journey)
        revenue = journey.revenue
        total_revenue += revenue
        for channel, credit in credits.items():
            total_credits[channel] += credit * revenue

    if total_revenue > 0:
        return {ch: round(v / total_revenue, 4) for ch, v in total_credits.items()}
    return dict(total_credits)


class IncrementalityTester:
    """
    Incrementality (lift) testing using holdout control groups.
    """

    def __init__(self):
        self.control_conversions = 0
        self.control_size = 0
        self.treatment_conversions = 0
        self.treatment_size = 0

    def add_control(self, n_users: int, n_conversions: int) -> None:
        self.control_size += n_users
        self.control_conversions += n_conversions

    def add_treatment(self, n_users: int, n_conversions: int) -> None:
        self.treatment_size += n_users
        self.treatment_conversions += n_conversions

    @property
    def control_cvr(self) -> float:
        if self.control_size == 0:
            return 0.0
        return self.control_conversions / self.control_size

    @property
    def treatment_cvr(self) -> float:
        if self.treatment_size == 0:
            return 0.0
        return self.treatment_conversions / self.treatment_size

    @property
    def lift(self) -> float:
        """Relative lift = (treatment_cvr - control_cvr) / control_cvr."""
        if self.control_cvr == 0:
            return 0.0
        return (self.treatment_cvr - self.control_cvr) / self.control_cvr

    @property
    def absolute_lift(self) -> float:
        return self.treatment_cvr - self.control_cvr

    def z_score(self) -> float:
        """Compute z-score for two-proportion z-test."""
        p_pool = (self.treatment_conversions + self.control_conversions) / max(
            1, self.treatment_size + self.control_size
        )
        se = math.sqrt(
            p_pool * (1 - p_pool) * (1 / max(1, self.treatment_size) + 1 / max(1, self.control_size))
        )
        if se == 0:
            return 0.0
        return (self.treatment_cvr - self.control_cvr) / se

    def is_significant(self, alpha: float = 0.05) -> bool:
        """Check if lift is statistically significant at given alpha (two-tailed)."""
        z = abs(self.z_score())
        # Z-score threshold for two-tailed test
        thresholds = {0.05: 1.96, 0.01: 2.576, 0.10: 1.645}
        threshold = thresholds.get(alpha, 1.96)
        return z >= threshold
