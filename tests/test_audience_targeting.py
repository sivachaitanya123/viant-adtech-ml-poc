"""Tests for audience_targeting module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.audience_targeting import (
    tokenize,
    ContentAffinityScorer,
    AudienceSegment,
    AudienceTargetingEngine,
    CollaborativeFilteringTargeter,
)


CORPUS = [
    "sports fitness gym workout running marathon",
    "cooking recipes food baking dinner cuisine",
    "technology software programming python machine learning",
    "travel adventure vacation beach mountain hiking",
    "fashion clothing shoes style outfit trendy",
]


# --- tokenize tests ---

def test_tokenize_simple():
    tokens = tokenize("Hello World AI")
    assert "hello" in tokens
    assert "world" in tokens
    assert "ai" in tokens

def test_tokenize_empty():
    assert tokenize("") == []


# --- ContentAffinityScorer tests ---

def test_scorer_fit():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    assert len(scorer._idf) > 0

def test_scorer_tfidf_not_empty():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    vec = scorer.compute_tfidf("sports workout fitness")
    assert len(vec) > 0

def test_scorer_cosine_self():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    vec = scorer.compute_tfidf("sports workout fitness")
    assert scorer.cosine_similarity(vec, vec) == pytest.approx(1.0)

def test_scorer_cosine_disjoint():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    v1 = {"apple": 1.0}
    v2 = {"orange": 1.0}
    assert scorer.cosine_similarity(v1, v2) == pytest.approx(0.0)

def test_scorer_affinity_relevant_vs_irrelevant():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    user_profile = "sports fitness running workout gym"
    relevant = "marathon running fitness gym training"
    irrelevant = "cooking baking recipes dinner"
    assert scorer.score(user_profile, relevant) > scorer.score(user_profile, irrelevant)


# --- AudienceSegment tests ---

def test_segment_creation():
    seg = AudienceSegment("seg1", "Sports Fans", ["sports", "fitness", "gym"])
    assert seg.segment_id == "seg1"

def test_segment_matches():
    scorer = ContentAffinityScorer()
    scorer.fit(CORPUS)
    seg = AudienceSegment("seg1", "Sports Fans", ["sports", "fitness", "gym"])
    score = seg.matches("running fitness marathon sports", scorer)
    assert score >= 0.0


# --- AudienceTargetingEngine tests ---

def test_engine_fit_required():
    engine = AudienceTargetingEngine()
    with pytest.raises(RuntimeError):
        engine.score_user("sports fan")

def test_engine_score_user():
    engine = AudienceTargetingEngine()
    engine.fit(CORPUS)
    engine.add_segment(AudienceSegment("s1", "Sports", ["sports", "fitness"]))
    engine.add_segment(AudienceSegment("s2", "Tech", ["technology", "python", "programming"]))
    scored = engine.score_user("machine learning python developer")
    assert len(scored) == 2
    # Tech segment should score higher for tech user
    assert scored[0][0].segment_id == "s2"

def test_engine_get_target_segments():
    engine = AudienceTargetingEngine()
    engine.fit(CORPUS)
    engine.add_segment(AudienceSegment("s1", "Sports", ["sports", "gym", "fitness", "running", "workout"]))
    segments = engine.get_target_segments("sports fitness running", min_score=0.0)
    assert len(segments) >= 0  # at least runs without error

def test_engine_no_segments():
    engine = AudienceTargetingEngine()
    engine.fit(CORPUS)
    scored = engine.score_user("any profile")
    assert scored == []


# --- CollaborativeFilteringTargeter tests ---

def test_cf_record_engagement():
    cf = CollaborativeFilteringTargeter()
    cf.record_engagement("user1", "ad_sports", 0.9)
    assert "user1" in cf.all_users()

def test_cf_recommend_for_unknown_user():
    cf = CollaborativeFilteringTargeter()
    recs = cf.recommend("unknown_user", top_k=5)
    assert recs == []

def test_cf_recommend_new_items():
    cf = CollaborativeFilteringTargeter()
    cf.record_engagement("user1", "ad_sports", 0.9)
    cf.record_engagement("user1", "ad_tech", 0.7)
    cf.record_engagement("user2", "ad_sports", 0.8)
    cf.record_engagement("user2", "ad_travel", 0.6)  # user1 hasn't seen this
    recs = cf.recommend("user1", top_k=3)
    item_ids = [r[0] for r in recs]
    assert "ad_travel" in item_ids  # should recommend unseen item

def test_cf_recommend_excludes_seen():
    cf = CollaborativeFilteringTargeter()
    cf.record_engagement("user1", "ad_sports", 0.9)
    cf.record_engagement("user2", "ad_sports", 0.9)
    cf.record_engagement("user2", "ad_tech", 0.5)
    recs = cf.recommend("user1", top_k=5)
    recommended_ids = [r[0] for r in recs]
    assert "ad_sports" not in recommended_ids  # already engaged

def test_cf_scores_descending():
    cf = CollaborativeFilteringTargeter()
    for i in range(5):
        cf.record_engagement(f"user{i}", "ad_sports", 0.9 - i * 0.1)
        cf.record_engagement(f"user{i}", "ad_travel", 0.4)
    cf.record_engagement("user0", "ad_cooking", 0.8)
    recs = cf.recommend("user1", top_k=3)
    scores = [s for _, s in recs]
    assert scores == sorted(scores, reverse=True)
