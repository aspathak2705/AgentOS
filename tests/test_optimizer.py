from __future__ import annotations

import random
from datetime import datetime, timedelta

import pytest

from agentos import BudgetOptimizer, CallableSource, ContextItem, ContextPlan
from agentos.assembly import dedupe
from conftest import NOW

PLAN = ContextPlan()


def mk(i, content, **kw) -> ContextItem:
    return ContextItem(id=str(i), content=content, source="s", **kw)


def cost(it: ContextItem) -> int:
    return len(it.content.split())


def select(items, budget, query="payment api error", opt=None, plan=PLAN):
    return (opt or BudgetOptimizer()).select(items, query, plan, budget, cost, NOW)


def test_budget_is_never_exceeded_on_random_inputs():
    rng = random.Random(3)
    for trial in range(60):
        items = [
            mk(
                i,
                " ".join(["payment"] * rng.randint(1, 30)),
                score=rng.random(),
                pinned=rng.random() < 0.1,
            )
            for i in range(rng.randint(1, 25))
        ]
        budget = rng.randint(1, 80)
        chosen, _ = select(items, budget)
        assert sum(cost(i) for i in chosen) <= budget, trial


def test_pinned_items_are_selected_first_even_with_low_score():
    items = [
        mk(1, "payment api error today", score=0.9),
        mk(2, "policy notice", score=0.0, pinned=True),
    ]
    chosen, _ = select(items, budget=10)
    assert chosen[0].id == "2"


def test_pinned_item_too_large_is_rejected_with_reason():
    items = [mk(1, "word " * 50, pinned=True, score=0.5)]
    chosen, decisions = select(items, budget=10)
    assert chosen == []
    assert "does not fit" in decisions[0].reason


def test_small_items_fill_space_left_by_a_large_one():
    items = [
        mk(1, "payment " * 20, score=0.95),  # best score but 20 tokens: cannot fit
        mk(2, "payment api error", score=0.5),
        mk(3, "api error again maybe", score=0.4),
    ]
    chosen, decisions = select(items, budget=9)
    assert {i.id for i in chosen} == {"2", "3"}
    assert any(d.item_id == "1" and "exceeds remaining budget" in d.reason for d in decisions)


def test_redundancy_penalty_prefers_diverse_items():
    near_dup = "payment api timeout error on gateway after release"
    items = [
        mk(1, near_dup, score=0.9),
        mk(2, near_dup + " again", score=0.89),
        mk(3, "database connection pool exhausted payment error", score=0.7),
    ]
    chosen, _ = select(
        items, budget=len(near_dup.split()) * 2 + 2, opt=BudgetOptimizer(mmr_lambda=0.8)
    )
    ids = [i.id for i in chosen]
    assert "1" in ids and "3" in ids and "2" not in ids


def test_unscored_items_fall_back_to_lexical_overlap():
    items = [mk(1, "completely unrelated words here"), mk(2, "payment api error details")]
    chosen, decisions = select(items, budget=50)
    assert [i.id for i in chosen] == ["2"]
    assert any("below minimum" in d.reason for d in decisions)


def test_recency_weight_changes_ranking():
    old = mk(1, "payment api error", score=0.8, timestamp=NOW - timedelta(days=300))
    new = mk(2, "payment api error", score=0.7, timestamp=NOW - timedelta(days=1))
    low = select([old, new], 3, plan=ContextPlan(recency_weight=0.0))[0]
    high = select([old, new], 3, plan=ContextPlan(recency_weight=1.0))[0]
    assert low[0].id == "1" and high[0].id == "2"


def test_chronological_order():
    a = mk(1, "payment api", score=0.9, timestamp=NOW - timedelta(days=5))
    b = mk(2, "payment error", score=0.5, timestamp=NOW - timedelta(days=9))
    chosen, _ = select([a, b], 10, opt=BudgetOptimizer(order="chronological"))
    assert [i.id for i in chosen] == ["2", "1"]


def test_every_item_gets_a_decision():
    items = [mk(i, "payment api error " * (i + 1), score=0.5) for i in range(6)]
    chosen, decisions = select(items, budget=12)
    assert len(decisions) == len(items)
    assert sum(d.action == "selected" for d in decisions) == len(chosen)


# ---- dedupe


def test_dedupe_ignores_case_and_whitespace_and_keeps_best():
    a = mk(1, "Disk  full on node-1", score=0.2)
    b = mk(2, "disk full on NODE-1", score=0.9)
    c = mk(3, "something else")
    kept, decisions = dedupe([a, b, c])
    assert [i.id for i in kept] == ["2", "3"]
    assert decisions[0].action == "deduplicated" and decisions[0].item_id == "1"


def test_dedupe_tie_prefers_newer_timestamp():
    a = mk(1, "same", timestamp=NOW - timedelta(days=3))
    b = mk(2, "same", timestamp=NOW - timedelta(days=1))
    kept, _ = dedupe([a, b])
    assert kept[0].id == "2"


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_item_score_is_validated(bad):
    with pytest.raises(ValueError):
        mk(1, "x", score=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"half_life_days": 0},
        {"half_life_days": -1},
        {"half_life_days": float("inf")},
        {"relevance_weight": -0.1},
        {"reliability_weight": -0.1},
        {"mmr_lambda": -0.1},
        {"mmr_lambda": 1.1},
        {"min_relevance": -0.1},
        {"min_relevance": 1.1},
        {"order": "random"},
        {"relevance_weight": float("nan")},
        {"mmr_lambda": True},
    ],
)
def test_optimizer_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BudgetOptimizer(**kwargs)


def test_optimizer_accepts_boundary_configuration():
    optimizer = BudgetOptimizer(
        relevance_weight=0,
        reliability_weight=0,
        mmr_lambda=0,
        min_relevance=0,
        half_life_days=0.001,
        order="chronological",
    )
    assert optimizer.order == "chronological"


def test_optimizer_handles_naive_now_and_future_timestamps():
    future = mk(1, "payment api error", score=0.9, timestamp=NOW + timedelta(days=10))
    naive_now = datetime(2026, 12, 1, 9, 0)
    opt = BudgetOptimizer()
    assert opt.recency(future, NOW) == 1.0
    chosen, _ = opt.select([future], "payment", PLAN, 100, cost, naive_now)
    assert [i.id for i in chosen] == ["1"]


def test_optimizer_zero_budget_selects_nothing():
    chosen, decisions = select([mk(1, "payment api", score=0.9)], budget=0)
    assert chosen == []
    assert decisions[0].action == "rejected"


def test_callable_source_bounds_generator_output():
    produced = 0

    def infinite(query, limit):
        nonlocal produced
        while True:
            produced += 1
            yield {"id": str(produced), "content": "payment api"}

    src = CallableSource("inf", infinite)
    items = src.retrieve("payment", limit=3)
    assert len(items) == 3
    assert produced == 3


# ---------------------------------------------------------------------------
# O(N²) optimization regression tests
# Reference implementation — verbatim copy of the original O(N³) algorithm.
# Used only by regression tests to verify output equivalence.
# ---------------------------------------------------------------------------

import agentos.tokens as _tokens_mod  # noqa: E402
from agentos.tokens import words as _words  # noqa: E402


def _reference_select(
    optimizer: BudgetOptimizer,
    items,
    query: str,
    plan,
    budget: int,
    cost_fn,
    now,
):
    """Original O(N³) implementation preserved for equivalence checking.

    Uses agentos.tokens.jaccard via module attribute lookup so that
    unittest.mock.patch("agentos.tokens.jaccard", ...) works correctly
    when counting calls in benchmarks.
    """
    from datetime import timezone

    now = now or datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    q_terms = set(_words(query))
    decisions: list = []
    term_sets = {id(it): set(_words(it.content)) for it in items}
    base = {id(it): optimizer.base_score(it, q_terms, plan, now) for it in items}
    cost = {id(it): cost_fn(it) for it in items}

    from agentos.models import Decision as _Decision

    def _reject(it, reason):
        decisions.append(
            _Decision(
                stage="optimizer",
                action="rejected",
                item_id=it.id,
                source=it.source,
                reason=reason,
            )
        )

    selected: list[ContextItem] = []
    remaining = budget

    pinned = sorted((it for it in items if it.pinned), key=lambda it: -base[id(it)])
    for it in pinned:
        if cost[id(it)] <= remaining:
            selected.append(it)
            remaining -= cost[id(it)]
            decisions.append(optimizer._selected(it, "pinned"))
        else:
            _reject(it, f"pinned item ({cost[id(it)]} tokens) does not fit remaining budget")

    pool: list[ContextItem] = []
    for it in items:
        if it.pinned:
            continue
        rel = optimizer.relevance(it, q_terms)
        if rel < optimizer.min_relevance:
            _reject(it, f"relevance {rel:.4f} below minimum {optimizer.min_relevance:g}")
        else:
            pool.append(it)

    while pool:
        fitting = [it for it in pool if cost[id(it)] <= remaining]
        for it in pool:
            if cost[id(it)] > remaining:
                _reject(it, f"{cost[id(it)]} tokens exceeds remaining budget ({remaining})")
        pool = fitting
        if not pool:
            break

        def _adjusted(it, _term_sets=term_sets, _base=base, _lam=optimizer.mmr_lambda):
            # Accesses `selected` by closure (live list), matching original behaviour.
            # Uses _tokens_mod.jaccard so unittest.mock.patch on agentos.tokens.jaccard
            # intercepts these calls.
            sim = max(
                (_tokens_mod.jaccard(_term_sets[id(it)], _term_sets[id(s)]) for s in selected),
                default=0.0,
            )
            return _base[id(it)] - _lam * sim

        best = max(pool, key=lambda it: (_adjusted(it), -pool.index(it)))
        score = _adjusted(best)
        pool.remove(best)
        selected.append(best)
        remaining -= cost[id(best)]
        decisions.append(
            _Decision(
                stage="optimizer",
                action="selected",
                item_id=best.id,
                source=best.source,
                reason=f"score={score:.2f}",
            )
        )

    if optimizer.order == "chronological":
        from datetime import timezone

        far_future = datetime.max.replace(tzinfo=timezone.utc)
        selected.sort(key=lambda it: it.timestamp or far_future)
    else:
        selected.sort(key=lambda it: (not it.pinned, -base[id(it)]))
    return selected, decisions


class TestOptimizerQuadratic:
    """Regression tests verifying the O(N²) optimized select() against the O(N³) reference."""

    def test_optimized_equals_reference_on_medium_input(self):
        """Optimized select() must produce identical item ordering as the O(N³) reference."""
        rng = random.Random(99)
        vocab = ["payment", "api", "error", "timeout", "gateway", "database", "cache",
                 "redis", "auth", "token", "session", "pod", "memory", "node", "ssl"]
        items = [
            mk(
                i,
                " ".join(rng.choices(vocab, k=rng.randint(3, 8))),
                score=round(rng.uniform(0.1, 0.9), 3),
            )
            for i in range(25)
        ]
        opt = BudgetOptimizer()
        chosen_opt, _ = select(items, budget=100, opt=opt)
        chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 100, cost, NOW)
        assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]

    def test_equal_score_candidates_deterministic(self):
        """Tie-breaking must be deterministic and identical between both implementations."""
        items = [mk(i, f"payment api word{i}", score=0.5) for i in range(10)]
        opt = BudgetOptimizer()
        chosen_opt_1, _ = select(items, budget=15, opt=opt)
        chosen_opt_2, _ = select(items, budget=15, opt=opt)
        chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 15, cost, NOW)
        assert [i.id for i in chosen_opt_1] == [i.id for i in chosen_opt_2]
        assert [i.id for i in chosen_opt_1] == [i.id for i in chosen_ref]

    def test_identical_content_items(self):
        """Items with identical content (Jaccard=1.0) must be handled identically."""
        same = "payment api error timeout"
        items = [mk(i, same, score=round(0.9 - i * 0.05, 2)) for i in range(5)]
        # budget for exactly 3 items (each item is 4 words)
        opt = BudgetOptimizer()
        chosen_opt, _ = select(items, budget=12, opt=opt)
        chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 12, cost, NOW)
        assert len(chosen_opt) == 3
        assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]
        # Highest-scored items should be first (scores 0.9, 0.85, 0.8 → ids 0, 1, 2)
        assert chosen_opt[0].id == "0"

    def test_empty_pool_returns_empty(self):
        """Empty candidate pool must produce empty results."""
        opt = BudgetOptimizer()
        chosen_opt, _ = select([], budget=100, opt=opt)
        chosen_ref, _ = _reference_select(opt, [], "payment api error", PLAN, 100, cost, NOW)
        assert chosen_opt == []
        assert chosen_ref == []

    def test_token_budget_boundary(self):
        """Items exceeding the remaining budget are rejected with an 'exceeds' reason."""
        # costs: 3, 3, 3, 4 words; budget=9 fits exactly 3 items of cost 3
        items = [
            mk(1, "payment api error", score=0.9),       # 3 tokens
            mk(2, "timeout gateway failure", score=0.8), # 3 tokens
            mk(3, "database connection pool", score=0.7), # 3 tokens
            mk(4, "redis cache miss error", score=0.6),   # 4 tokens
        ]
        opt = BudgetOptimizer()
        chosen, decisions = select(items, budget=9, opt=opt)
        assert len(chosen) == 3
        assert sum(cost(it) for it in chosen) <= 9
        assert any(
            d.item_id == "4" and "exceeds" in d.reason for d in decisions
        )

    def test_different_orderings_internally_consistent(self):
        """Optimized select must be deterministic given the same input ordering."""
        items = [
            mk(1, "payment api error timeout gateway", score=0.9),
            mk(2, "database shard connection pool exhausted", score=0.7),
            mk(3, "cache miss redis cluster payment api", score=0.6),
            mk(4, "user session token expired auth", score=0.5),
            mk(5, "kubernetes pod restart oom memory", score=0.4),
            mk(6, "ssl certificate expiry gateway", score=0.35),
            mk(7, "log aggregation pipeline failure", score=0.3),
            mk(8, "metric scrape timeout prometheus", score=0.25),
        ]
        opt = BudgetOptimizer()
        chosen_1a, _ = select(items, budget=20, opt=opt)
        chosen_1b, _ = select(items, budget=20, opt=opt)
        assert [i.id for i in chosen_1a] == [i.id for i in chosen_1b]

        rev = list(reversed(items))
        chosen_2a, _ = select(rev, budget=20, opt=opt)
        chosen_2b, _ = select(rev, budget=20, opt=opt)
        assert [i.id for i in chosen_2a] == [i.id for i in chosen_2b]

    def test_incremental_similarity_matches_full_recompute(self):
        """Verify incremental max_sim values equal full recomputation at every greedy step."""
        items = [
            mk(1, "payment api error timeout gateway release deployment", score=0.9),
            mk(2, "payment api timeout slow latency degraded service", score=0.88),
            mk(3, "database pool exhausted connection shard replica", score=0.75),
            mk(4, "cache redis miss eviction memory payment bucket", score=0.65),
            mk(5, "kubernetes pod restart oom memory node failure", score=0.55),
            mk(6, "payment gateway ssl certificate expiry renewal", score=0.52),
            mk(7, "log aggregation pipeline timeout failure event", score=0.45),
            mk(8, "metric scrape timeout prometheus pull node", score=0.4),
            mk(9, "auth token expired session refresh api", score=0.38),
            mk(10, "deployment rollback canary payment gateway", score=0.35),
            mk(11, "cdn edge cache invalidation payment api", score=0.32),
            mk(12, "queue backpressure worker payment processing", score=0.3),
            mk(13, "circuit breaker tripped payment gateway api", score=0.28),
            mk(14, "rate limit exceeded payment api endpoint", score=0.25),
            mk(15, "health check failure pod liveness probe", score=0.22),
        ]
        opt = BudgetOptimizer(mmr_lambda=0.5)
        chosen_opt, _ = select(items, budget=50, opt=opt)
        chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 50, cost, NOW)
        # If incremental tracking is correct, selections must be identical to full recomputation
        assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]

    def test_pinned_item_similarity_backfilled(self):
        """
        Pinned items are selected before the greedy loop; the optimized implementation
        must still apply the MMR penalty for similarity to those pinned items on the
        first greedy step — identical to the original O(N³) algorithm whose adjusted()
        closed over the live `selected` list that already contained pinned items.
        """
        pinned_content = "payment api error timeout gateway"
        # Candidate A shares all vocabulary with the pinned item (Jaccard ≈ high)
        # Candidate B is unrelated — without backfill, A gets zero penalty and wins
        items = [
            mk("p1", pinned_content, score=0.95, pinned=True),
            mk("A", "payment api error timeout gateway release", score=0.8),
            mk("B", "database shard connection pool exhausted replica", score=0.75),
        ]
        opt = BudgetOptimizer(mmr_lambda=0.9)
        chosen_opt, _ = select(items, budget=20, opt=opt)
        chosen_ref, _ = _reference_select(
            opt, items, "payment api error", PLAN, 20, cost, NOW
        )
        assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref], (
            f"optimized={[i.id for i in chosen_opt]} ref={[i.id for i in chosen_ref]}"
        )

    def test_similarity_call_count_scales_quadratically(self):
        """
        Verify O(N²) complexity by counting jaccard calls.

        Uses N=400 items with a budget that selects K≈50 items.
        - Optimized (incremental): ~K*N calls total — O(K·N), bounded by N*(N-1)//2.
        - Reference (full recompute): ~K²*N/2 calls total — O(K²·N), i.e. cubic in K.
        We confirm: opt_calls <= N*(N-1)//2 and opt_calls < ref_calls.
        """
        from unittest.mock import patch

        from agentos.tokens import jaccard as real_jaccard

        N = 400
        rng = random.Random(42)
        vocab = ["payment", "api", "error", "timeout", "gateway", "database", "cache",
                 "redis", "auth", "token", "session", "pod", "memory", "node", "ssl",
                 "deploy", "queue", "circuit", "metric", "log"]
        # Each item has 5 words; budget of 250 → selects ~50 items (5 words each)
        items = [
            mk(i, " ".join(rng.choices(vocab, k=5)), score=round(0.1 + (N - i) / N * 0.8, 4))
            for i in range(N)
        ]
        opt = BudgetOptimizer()
        query = "payment api error"
        budget = 250  # selects approximately 50 items (each costs ~5 words after stopword removal)

        ref_calls = 0

        def counting_jaccard_ref(a, b):
            nonlocal ref_calls
            ref_calls += 1
            return real_jaccard(a, b)

        opt_calls = 0

        def counting_jaccard_opt(a, b):
            nonlocal opt_calls
            opt_calls += 1
            return real_jaccard(a, b)

        with patch("agentos.tokens.jaccard", counting_jaccard_ref):
            ref_chosen, _ = _reference_select(opt, items, query, PLAN, budget, cost, NOW)

        with patch("agentos.optimizer.jaccard", counting_jaccard_opt):
            opt_chosen, _ = select(items, budget=budget, opt=opt)

        K = len(opt_chosen)
        print(f"\n  N={N}, K={K} items selected")
        print(f"  optimized jaccard calls: {opt_calls}")
        print(f"  reference jaccard calls: {ref_calls}")
        print(f"  upper bound N*(N-1)//2 = {N * (N - 1) // 2}")

        # Both implementations must agree on what was selected
        assert [i.id for i in opt_chosen] == [i.id for i in ref_chosen], (
            "optimized and reference must select the same items"
        )
        # Optimized must use at most N*(N-1)//2 calls (upper bound for O(N²) incremental updates)
        assert opt_calls <= N * (N - 1) // 2, (
            f"optimized used {opt_calls} calls, expected ≤ {N * (N - 1) // 2}"
        )
        # Reference must use substantially more calls than optimized (demonstrating the gap)
        assert ref_calls > opt_calls, (
            f"reference ({ref_calls}) should use more calls than optimized ({opt_calls})"
        )
        # With K items selected, reference makes ~K*(K-1)/2 * average_pool_size calls,
        # while optimized makes ~K * average_pool_size calls; ratio should be at least K/2
        if K >= 10:
            ratio = ref_calls / max(opt_calls, 1)
            assert ratio >= K / 4, (
                f"expected ref/opt ratio ≥ {K / 4:.1f}, got {ratio:.1f} "
                f"(ref={ref_calls}, opt={opt_calls})"
            )
