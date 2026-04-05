"""Tests for attribution module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.attribution import (
    TouchPoint,
    CustomerJourney,
    LastTouchAttribution,
    FirstTouchAttribution,
    LinearAttribution,
    TimeDecayAttribution,
    ShapleyAttribution,
    aggregate_attribution,
    IncrementalityTester,
)


def make_journey(channels, converted=True, revenue=100.0):
    tps = [TouchPoint(ch, float(i)) for i, ch in enumerate(channels)]
    return CustomerJourney("j1", tps, converted=converted, revenue=revenue)


# --- LastTouch tests ---

def test_last_touch_single():
    j = make_journey(["display", "search"])
    model = LastTouchAttribution()
    credits = model.attribute(j)
    assert credits["search"] == 1.0
    assert credits["display"] == 0.0

def test_last_touch_not_converted():
    j = make_journey(["display"], converted=False)
    model = LastTouchAttribution()
    credits = model.attribute(j)
    assert all(v == 0.0 for v in credits.values())


# --- FirstTouch tests ---

def test_first_touch_single():
    j = make_journey(["display", "search"])
    model = FirstTouchAttribution()
    credits = model.attribute(j)
    assert credits["display"] == 1.0
    assert credits["search"] == 0.0


# --- Linear Attribution tests ---

def test_linear_equal_split():
    j = make_journey(["a", "b", "c"])
    model = LinearAttribution()
    credits = model.attribute(j)
    assert abs(sum(credits.values()) - 1.0) < 1e-6
    for v in credits.values():
        assert abs(v - 1 / 3) < 1e-6

def test_linear_not_converted():
    j = make_journey(["a", "b"], converted=False)
    model = LinearAttribution()
    credits = model.attribute(j)
    assert all(v == 0.0 for v in credits.values())


# --- TimeDecay tests ---

def test_time_decay_last_gets_more():
    j = make_journey(["display", "email", "search"])
    model = TimeDecayAttribution(half_life=1.0)
    credits = model.attribute(j)
    assert credits["search"] > credits["display"]

def test_time_decay_sums_to_one():
    j = make_journey(["a", "b", "c", "d"])
    model = TimeDecayAttribution()
    credits = model.attribute(j)
    assert abs(sum(credits.values()) - 1.0) < 1e-6


# --- Shapley Attribution tests ---

def test_shapley_single_channel():
    j = make_journey(["display"])
    model = ShapleyAttribution()
    credits = model.attribute(j)
    assert credits["display"] == pytest.approx(1.0)

def test_shapley_two_channels_equal():
    # With no conversion model, equal marginal contributions
    j = make_journey(["a", "b"])
    model = ShapleyAttribution()
    credits = model.attribute(j)
    assert abs(credits["a"] - credits["b"]) < 0.3  # approximately equal with default model

def test_shapley_sum_to_one():
    j = make_journey(["display", "search", "email"])
    model = ShapleyAttribution()
    credits = model.attribute(j)
    assert abs(sum(credits.values()) - 1.0) < 1e-6

def test_shapley_with_model():
    conversion_model = {
        frozenset(): 0.0,
        frozenset(["a"]): 0.3,
        frozenset(["b"]): 0.1,
        frozenset(["a", "b"]): 0.5,
    }
    j = make_journey(["a", "b"])
    model = ShapleyAttribution(conversion_model)
    credits = model.attribute(j)
    # a contributes more than b
    assert credits["a"] > credits["b"]


# --- Aggregate Attribution tests ---

def test_aggregate_attribution():
    journeys = [make_journey(["display", "search"], revenue=100.0) for _ in range(3)]
    model = LinearAttribution()
    agg = aggregate_attribution(journeys, model)
    assert "display" in agg
    assert "search" in agg

def test_aggregate_no_conversions():
    journeys = [make_journey(["a", "b"], converted=False)]
    model = LinearAttribution()
    agg = aggregate_attribution(journeys, model)
    assert all(v == 0.0 for v in agg.values())


# --- IncrementalityTester tests ---

def test_incrementality_lift():
    tester = IncrementalityTester()
    tester.add_control(1000, 50)
    tester.add_treatment(1000, 80)
    assert tester.lift > 0

def test_incrementality_no_lift():
    tester = IncrementalityTester()
    tester.add_control(1000, 50)
    tester.add_treatment(1000, 50)
    assert tester.lift == pytest.approx(0.0)

def test_incrementality_significant():
    tester = IncrementalityTester()
    tester.add_control(10000, 100)
    tester.add_treatment(10000, 200)
    assert tester.is_significant(alpha=0.05)

def test_incrementality_not_significant():
    tester = IncrementalityTester()
    tester.add_control(100, 5)
    tester.add_treatment(100, 6)
    assert not tester.is_significant(alpha=0.05)
