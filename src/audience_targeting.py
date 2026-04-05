"""
Audience Targeting — NLP-based audience segmentation and personalization.

Implements content affinity scoring, audience segment construction,
and collaborative filtering for ad-tech targeting.
Uses only Python stdlib.
"""

from __future__ import annotations
import math
import re
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict


def tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r"\w+", text.lower())


class ContentAffinityScorer:
    """
    NLP-based content affinity scoring.

    Scores how well a piece of content matches a user's interest profile
    using TF-IDF weighted keyword matching.
    """

    def __init__(self):
        self._idf: Dict[str, float] = {}
        self._corpus_size: int = 0

    def fit(self, documents: List[str]) -> None:
        """Compute IDF from a corpus of content documents."""
        self._corpus_size = len(documents)
        df: Counter = Counter()
        for doc in documents:
            tokens = set(tokenize(doc))
            for token in tokens:
                df[token] += 1
        self._idf = {
            term: math.log(self._corpus_size / (freq + 1))
            for term, freq in df.items()
        }

    def compute_tfidf(self, text: str) -> Dict[str, float]:
        """Compute TF-IDF vector for a text."""
        tokens = tokenize(text)
        if not tokens:
            return {}
        tf = Counter(tokens)
        n = len(tokens)
        return {
            term: (count / n) * self._idf.get(term, 0.0)
            for term, count in tf.items()
        }

    def cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """Compute cosine similarity between two TF-IDF vectors."""
        common = set(vec1) & set(vec2)
        dot = sum(vec1[t] * vec2[t] for t in common)
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def score(self, user_interests: str, content: str) -> float:
        """Score content relevance to user interests."""
        user_vec = self.compute_tfidf(user_interests)
        content_vec = self.compute_tfidf(content)
        return round(self.cosine_similarity(user_vec, content_vec), 4)


class AudienceSegment:
    """Represents a targetable audience segment."""

    def __init__(self, segment_id: str, name: str, keywords: List[str], min_affinity: float = 0.1):
        self.segment_id = segment_id
        self.name = name
        self.keywords = keywords
        self.min_affinity = min_affinity
        self.user_count: int = 0

    def matches(self, user_profile: str, scorer: ContentAffinityScorer) -> float:
        """Return affinity score between user profile and this segment."""
        segment_text = " ".join(self.keywords)
        return scorer.score(user_profile, segment_text)

    def __repr__(self) -> str:
        return f"AudienceSegment({self.segment_id!r}: {self.name!r})"


class AudienceTargetingEngine:
    """
    End-to-end audience targeting engine.

    Scores users against segments and returns targeting recommendations.
    """

    def __init__(self):
        self.scorer = ContentAffinityScorer()
        self.segments: List[AudienceSegment] = []
        self._fitted = False

    def fit(self, corpus: List[str]) -> None:
        """Fit the affinity scorer on a document corpus."""
        self.scorer.fit(corpus)
        self._fitted = True

    def add_segment(self, segment: AudienceSegment) -> None:
        self.segments.append(segment)

    def score_user(self, user_profile: str) -> List[Tuple[AudienceSegment, float]]:
        """Score a user against all segments, sorted by affinity."""
        if not self._fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        scored = [
            (seg, seg.matches(user_profile, self.scorer))
            for seg in self.segments
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def get_target_segments(
        self,
        user_profile: str,
        min_score: float = 0.05,
    ) -> List[AudienceSegment]:
        """Return segments with affinity above threshold."""
        scored = self.score_user(user_profile)
        return [seg for seg, score in scored if score >= min_score]


class CollaborativeFilteringTargeter:
    """
    User-item collaborative filtering for ad personalization.

    Uses item-based CF with cosine similarity on engagement history.
    """

    def __init__(self):
        self.user_item_matrix: Dict[str, Dict[str, float]] = defaultdict(dict)

    def record_engagement(self, user_id: str, item_id: str, score: float) -> None:
        """Record a user's engagement with an ad/content item."""
        self.user_item_matrix[user_id][item_id] = score

    def _user_similarity(self, user1: str, user2: str) -> float:
        """Compute cosine similarity between two user engagement vectors."""
        vec1 = self.user_item_matrix.get(user1, {})
        vec2 = self.user_item_matrix.get(user2, {})
        common = set(vec1) & set(vec2)
        if not common:
            return 0.0
        dot = sum(vec1[i] * vec2[i] for i in common)
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def recommend(self, user_id: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Recommend items for a user using user-based CF."""
        if user_id not in self.user_item_matrix:
            return []

        target_items = set(self.user_item_matrix[user_id].keys())
        item_scores: Dict[str, float] = defaultdict(float)
        sim_sums: Dict[str, float] = defaultdict(float)

        for other_user, items in self.user_item_matrix.items():
            if other_user == user_id:
                continue
            sim = self._user_similarity(user_id, other_user)
            if sim <= 0:
                continue
            for item, score in items.items():
                if item not in target_items:
                    item_scores[item] += sim * score
                    sim_sums[item] += sim

        predicted = {
            item: item_scores[item] / sim_sums[item]
            for item in item_scores
            if sim_sums[item] > 0
        }
        ranked = sorted(predicted.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def all_users(self) -> List[str]:
        return list(self.user_item_matrix.keys())
