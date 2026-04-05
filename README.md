# viant-adtech-ml-poc

**Staff Applied Scientist POC — Ad-Tech Targeting, Causal Attribution & Bid Optimization**

Built by Sivachaitanyakumar Reddy Yarrakalva as a demonstration of ML for programmatic advertising systems.

GitHub: https://github.com/sivachaitanya123/viant-adtech-ml-poc

---

## What This Demonstrates

This POC simulates the core ML capabilities required for a Staff Applied Scientist role at Viant Technology:

1. **Bid Optimization** — Thompson Sampling and UCB bandit algorithms for RTB campaign optimization with bid shading and CPA tracking
2. **Causal Attribution** — Shapley value, last-touch, first-touch, linear, and time-decay attribution with incrementality (lift) testing
3. **Audience Targeting** — NLP content affinity scoring, audience segment construction, and collaborative filtering personalization

---

## Project Structure

```
viant-adtech-ml-poc/
├── src/
│   ├── bidding.py             # BanditArm, ThompsonSamplingBandit, UCBBandit, BidOptimizer
│   ├── attribution.py         # TouchPoint, CustomerJourney, LastTouch/FirstTouch/Linear/TimeDecay/Shapley, IncrementalityTester
│   └── audience_targeting.py  # ContentAffinityScorer, AudienceSegment, AudienceTargetingEngine, CollaborativeFilteringTargeter
└── tests/
    ├── test_bidding.py           # 18 tests
    ├── test_attribution.py       # 18 tests
    └── test_audience_targeting.py # 18 tests
```

---

## Key Capabilities

### Bid Optimization (RTB)
- **Thompson Sampling Bandit**: Beta-Bernoulli conjugate model for CTR-optimal arm selection; full simulation with regret tracking
- **UCB1 Bandit**: Upper Confidence Bound with exploration-exploitation tradeoff
- **BidOptimizer**: Expected-value bidding (bid = target_CPA × CVR × CTR), bid shading using win-rate estimates, CPA and CTR tracking

### Causal Attribution
- **Last-Touch, First-Touch, Linear**: classical attribution baselines
- **Time-Decay**: exponential decay with configurable half-life weighting toward conversion
- **Shapley Value Attribution**: exact Shapley computation for credit allocation across all channel coalitions
- **IncrementalityTester**: two-proportion z-test for holdout-based lift measurement and statistical significance testing

### Audience Targeting
- **ContentAffinityScorer**: TF-IDF weighted cosine similarity for user interest × content matching
- **AudienceSegment**: keyword-defined targetable segments with affinity threshold filtering
- **AudienceTargetingEngine**: multi-segment scoring and recommendation pipeline
- **CollaborativeFilteringTargeter**: user-based CF with cosine similarity on engagement history

---

## Running Tests

```bash
cd viant-adtech-ml-poc
python -m pytest tests/ -v
```

**Result:** 54 tests, all passing. No external dependencies — stdlib only.

---

## Relevance to Viant Staff Applied Scientist Role

| JD Requirement | POC Demonstration |
|---|---|
| Reinforcement learning for RTB | Thompson Sampling + UCB bandit with full simulation |
| A/B testing and causal inference | IncrementalityTester with two-proportion z-test |
| Multi-touch attribution | Shapley value + time-decay + linear models |
| NLP audience targeting | TF-IDF content affinity scoring + segment construction |
| Personalization | CollaborativeFilteringTargeter with user-based CF |
| Bid optimization | Expected-value bidding + bid shading algorithms |
| Ad-tech (RTB, DSP, CPM, CPA) | BidOptimizer with full impression tracking |
