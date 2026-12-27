# Implementation Plan — BudgetOptimizer.select() O(N²) Optimization

## Context discovered during exploration

- **Source**: `src/agentos/optimizer.py` — single class `BudgetOptimizer`, method `select()`.
- **Bottleneck 1 (O(N³))**: Inside the greedy while-loop, the `adjusted(it)` closure calls
  `max(jaccard(..., s) for s in selected)` — at step k that is k × (N−k) jaccard calls, O(N³) total.
- **Bottleneck 2 (O(N) per step)**: `max(pool, key=lambda it: (adjusted(it), -pool.index(it)))` —
  `pool.index(it)` is a linear scan on the winning item, O(N) per greedy step.
- **`jaccard`** is defined in `src/agentos/tokens.py`; it is a pure function and unchanged.
- **Test file**: `tests/test_optimizer.py` imports `BudgetOptimizer` and a `select()` helper.
  The existing 18 tests all use the public API; none inspect internal implementation.
- **Build/test commands** (from `pyproject.toml`):
  - Tests: `pytest -q` (testpaths = `tests`)
  - Lint: `ruff check src tests`
  - Types: `mypy src/agentos`
- **Git**: currently on `main`, HEAD `d080c98`. Branch `perf/2-budget-optimizer-quadratic` does
  not yet exist.
- **Report path**: `c:\Users\chint\AgentOS\AgentOS\.agents\tasks\optimizer-quadratic-report.md`

---

## Plan

- [ ] 1. Create git branch `perf/2-budget-optimizer-quadratic`.
      Switch to the new branch before any file edits so no changes land on main.
      Files: (git operation only)
      Verify: `git branch --show-current` prints `perf/2-budget-optimizer-quadratic`.

- [ ] 2. Apply the two O(N²) changes to `src/agentos/optimizer.py`.

      **Change A — precompute original-index map (O(N) one-time, eliminates O(N) pool.index calls):**

      Immediately before the `while pool:` loop, add:
      ```python
      # Precompute original position for deterministic tie-breaking in O(1) per lookup.
      orig_index: dict[int, int] = {id(it): i for i, it in enumerate(pool)}
      ```

      **Change B — incremental max-similarity tracking (reduces O(N³) → O(N²)):**

      Immediately before the `while pool:` loop (after orig_index), add:
      ```python
      # max_sim[id(c)] tracks the highest Jaccard similarity candidate c has to any
      # already-selected item.  Updated incrementally: when a new item is selected we
      # only compute jaccard against THAT item, never re-scan previously selected ones.
      max_sim: dict[int, float] = {id(it): 0.0 for it in pool}
      ```

      **Change C — rewrite `adjusted()` to use max_sim:**

      Remove the current `adjusted` closure:
      ```python
      def adjusted(it: ContextItem) -> float:
          sim = max(
              (jaccard(term_sets[id(it)], term_sets[id(s)]) for s in selected), default=0.0
          )
          return base[id(it)] - self.mmr_lambda * sim
      ```
      Replace with:
      ```python
      def adjusted(it: ContextItem) -> float:
          # max_sim[id(it)] is kept current by the incremental update below.
          return base[id(it)] - self.mmr_lambda * max_sim[id(it)]
      ```

      **Change D — fix the tie-breaking key to use orig_index:**

      Replace:
      ```python
      best = max(pool, key=lambda it: (adjusted(it), -pool.index(it)))
      ```
      With:
      ```python
      best = max(pool, key=lambda it: (adjusted(it), -orig_index[id(it)]))
      ```

      **Change E — incremental similarity update after each selection:**

      After `pool.remove(best)` and before `selected.append(best)` ... wait — the update
      must run after `best` is removed from pool so we don't update best against itself.
      Insert this block immediately after `pool.remove(best)`:
      ```python
      # Incrementally update max_sim for remaining candidates against the newly selected item.
      for c in pool:
          new_sim = jaccard(term_sets[id(c)], term_sets[id(best)])
          if new_sim > max_sim[id(c)]:
              max_sim[id(c)] = new_sim
      ```
      Then `selected.append(best)` follows as before.

      Note on correctness: at this point `selected` does not yet contain `best`, so
      `adjusted(it)` (which reads `max_sim`) is still consistent with the semantics —
      max similarity against *previously* selected items, not including `best` itself.
      The incremental update runs after selection is recorded, before the next
      `max(pool, ...)` call, so the invariant is re-established before it matters.

      Files: `src/agentos/optimizer.py`
      Verify: `pytest -q tests/test_optimizer.py` — all 18 existing tests pass.

- [ ] 3. Add a frozen reference implementation and 8 new tests to `tests/test_optimizer.py`.

      **3a. Add `_reference_select` at module level** (after imports, before existing tests).
      This is a verbatim copy of the original O(N³) `select()` body, exposed as a free
      function so equivalence tests can call it without touching the optimized path.

      ```python
      # ---------------------------------------------------------------------------
      # Reference implementation — verbatim copy of the original O(N³) algorithm.
      # Used only by regression tests to verify output equivalence.
      # ---------------------------------------------------------------------------
      from agentos.tokens import jaccard, words as _words  # noqa: E402

      def _reference_select(
          optimizer: BudgetOptimizer,
          items,
          query: str,
          plan,
          budget: int,
          cost_fn,
          now,
      ):
          """Original O(N³) implementation preserved for equivalence checking."""
          from datetime import timezone
          now = now or datetime.now(timezone.utc)  # type: ignore[assignment]
          if now.tzinfo is None:
              now = now.replace(tzinfo=timezone.utc)
          q_terms = set(_words(query))
          decisions: list = []
          term_sets = {id(it): set(_words(it.content)) for it in items}
          base = {id(it): optimizer.base_score(it, q_terms, plan, now) for it in items}
          cost = {id(it): cost_fn(it) for it in items}

          def _reject(it, reason):
              from agentos.models import Decision
              decisions.append(Decision(stage="optimizer", action="rejected",
                                        item_id=it.id, source=it.source, reason=reason))

          selected = []
          remaining = budget

          pinned = sorted((it for it in items if it.pinned), key=lambda it: -base[id(it)])
          for it in pinned:
              if cost[id(it)] <= remaining:
                  selected.append(it)
                  remaining -= cost[id(it)]
                  decisions.append(optimizer._selected(it, "pinned"))
              else:
                  _reject(it, f"pinned item ({cost[id(it)]} tokens) does not fit remaining budget")

          pool = []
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

              def _adjusted(it, _sel=selected, _term_sets=term_sets, _base=base, _lam=optimizer.mmr_lambda):
                  sim = max(
                      (jaccard(_term_sets[id(it)], _term_sets[id(s)]) for s in _sel), default=0.0
                  )
                  return _base[id(it)] - _lam * sim

              best = max(pool, key=lambda it: (_adjusted(it), -pool.index(it)))
              score = _adjusted(best)
              pool.remove(best)
              selected.append(best)
              remaining -= cost[id(best)]
              from agentos.models import Decision
              decisions.append(Decision(stage="optimizer", action="selected",
                                        item_id=best.id, source=best.source,
                                        reason=f"score={score:.2f}"))

          from datetime import datetime, timezone
          if optimizer.order == "chronological":
              far_future = datetime.max.replace(tzinfo=timezone.utc)
              selected.sort(key=lambda it: it.timestamp or far_future)
          else:
              selected.sort(key=lambda it: (not it.pinned, -base[id(it)]))
          return selected, decisions
      ```

      **3b. Add 8 new test functions** after all existing tests (before the last blank line):

      ```python
      # ---- O(N²) optimization regression tests


      def test_optimized_matches_reference_on_mixed_items():
          """Optimized select() must produce identical output to the O(N³) reference."""
          items = [
              mk(1, "payment api error timeout gateway release", score=0.9),
              mk(2, "payment api error timeout gateway release", score=0.85),
              mk(3, "database connection pool exhausted shard", score=0.7),
              mk(4, "cache miss redis cluster payment", score=0.6),
              mk(5, "user auth token expired session", score=0.5),
          ]
          opt = BudgetOptimizer()
          chosen_opt, dec_opt = select(items, budget=20, opt=opt)
          chosen_ref, dec_ref = _reference_select(opt, items, "payment api error", PLAN, 20, cost, NOW)
          assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]
          assert [d.action for d in dec_opt] == [d.action for d in dec_ref]


      def test_optimized_matches_reference_equal_scores():
          """Tie-breaking must be deterministic and identical between implementations."""
          # All items have equal base scores; tie is broken by original pool position (lower index wins).
          items = [mk(i, f"payment api word{i}", score=0.5) for i in range(6)]
          opt = BudgetOptimizer()
          chosen_opt, _ = select(items, budget=15, opt=opt)
          chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 15, cost, NOW)
          assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]


      def test_optimized_matches_reference_identical_content():
          """Items with identical content (Jaccard = 1.0) must be handled identically."""
          same = "payment api error on gateway"
          items = [mk(i, same, score=0.8 - i * 0.05) for i in range(5)]
          opt = BudgetOptimizer()
          chosen_opt, _ = select(items, budget=20, opt=opt)
          chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 20, cost, NOW)
          assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]


      def test_optimized_matches_reference_empty_pool():
          """Empty candidate pool must produce empty results in both implementations."""
          opt = BudgetOptimizer()
          chosen_opt, dec_opt = select([], budget=100, opt=opt)
          chosen_ref, dec_ref = _reference_select(opt, [], "payment api error", PLAN, 100, cost, NOW)
          assert chosen_opt == []
          assert chosen_ref == []


      def test_optimized_matches_reference_budget_boundary():
          """Item exactly at budget boundary must behave identically."""
          items = [
              mk(1, "payment api error", score=0.9),   # 3 tokens
              mk(2, "payment timeout", score=0.8),      # 2 tokens
              mk(3, "api gateway failure payment", score=0.7),  # 4 tokens
          ]
          opt = BudgetOptimizer()
          for budget in (1, 2, 3, 4, 5, 6, 7, 8, 9):
              chosen_opt, _ = select(items, budget=budget, opt=opt)
              chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, budget, cost, NOW)
              assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref], f"budget={budget}"


      def test_optimized_matches_reference_different_orderings():
          """Input order must not change which items are selected relative to reference."""
          import random
          items = [
              mk(1, "payment api error timeout gateway", score=0.9),
              mk(2, "database shard connection pool", score=0.7),
              mk(3, "cache miss redis payment api", score=0.6),
              mk(4, "user session token expired auth", score=0.5),
          ]
          opt = BudgetOptimizer()
          rng = random.Random(42)
          for _ in range(5):
              shuffled = items[:]
              rng.shuffle(shuffled)
              chosen_opt, _ = select(shuffled, budget=15, opt=opt)
              chosen_ref, _ = _reference_select(opt, shuffled, "payment api error", PLAN, 15, cost, NOW)
              assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]


      def test_incremental_similarity_correctness():
          """max_sim values must equal full recomputation at every greedy step."""
          # We verify the invariant indirectly: if the optimized output equals the reference
          # output on a diverse set, the incremental updates must have been correct.
          items = [
              mk(1, "payment api error timeout gateway release deployment", score=0.9),
              mk(2, "payment api timeout slow latency degraded", score=0.88),
              mk(3, "database pool exhausted connection shard replica", score=0.75),
              mk(4, "cache redis miss eviction memory payment", score=0.65),
              mk(5, "kubernetes pod restart oom memory node", score=0.55),
              mk(6, "payment gateway ssl certificate expiry", score=0.52),
          ]
          opt = BudgetOptimizer(mmr_lambda=0.5)
          chosen_opt, _ = select(items, budget=30, opt=opt)
          chosen_ref, _ = _reference_select(opt, items, "payment api error", PLAN, 30, cost, NOW)
          assert [i.id for i in chosen_opt] == [i.id for i in chosen_ref]


      def test_similarity_calculations_scale_quadratically():
          """
          Verify O(N²) complexity by counting jaccard calls.

          With N candidates, the reference makes O(N³) calls and the optimized version
          makes O(N²) calls.  We instrument jaccard to count invocations and confirm
          the optimized count is at most N² (allowing a small constant factor),
          while the reference count exceeds N²·(some threshold).
          """
          import math
          from unittest.mock import patch
          from agentos.tokens import jaccard as real_jaccard

          N = 40  # large enough to show the gap, small enough to be fast
          items = [mk(i, f"payment api error word{i} extra{i}", score=0.9 - i * 0.01) for i in range(N)]
          opt = BudgetOptimizer()
          query = "payment api error"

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
              _reference_select(opt, items, query, PLAN, 10000, cost, NOW)

          with patch("agentos.optimizer.jaccard", counting_jaccard_opt):
              select(items, budget=10000, opt=opt)

          # Optimized must use at most N² calls (with a generous constant).
          assert opt_calls <= N * N, f"optimized used {opt_calls} calls, expected ≤ {N*N}"
          # Reference should use substantially more than N² calls for N=40.
          assert ref_calls > N * N // 2, f"reference used only {ref_calls} calls; test may be wrong"
          # Confirm the gap is real (reference uses more calls than optimized).
          assert ref_calls > opt_calls, (
              f"reference ({ref_calls}) should use more calls than optimized ({opt_calls})"
          )
      ```

      Note on `_adjusted` closure capture in `_reference_select`: the inner function must
      capture `selected` by reference snapshot at each iteration, exactly as the original
      does. Use a default-argument capture `_sel=selected` trick shown above to avoid the
      late-binding closure bug that could make the reference behave differently from the
      original. Actually — the original uses a simple `for s in selected` with no default
      capture, and this is fine because `selected` grows in place; keep the reference
      implementation identical to the original (no default-arg trick).

      Files: `tests/test_optimizer.py`
      Verify: `pytest -q tests/test_optimizer.py` — all 26 tests pass (18 existing + 8 new).

- [ ] 4. Run lint and type checks; fix any issues.

      Run:
      ```
      ruff check src tests
      mypy src/agentos
      ```
      The only new code in `src/` is in `optimizer.py`. Likely issues to watch for:
      - `max_sim` and `orig_index` are `dict[int, int]` / `dict[int, float]` — both are
        valid under `mypy --strict` with no extra imports needed.
      - The `for c in pool:` loop inside the while body is correctly indented.

      Files: `src/agentos/optimizer.py` (fix any lint/type errors found)
      Verify: `ruff check src tests` exits 0; `mypy src/agentos` exits 0.

- [ ] 5. Run the full test suite.

      ```
      pytest -q
      ```
      All tests (not just `test_optimizer.py`) must pass.

      Files: none
      Verify: `pytest -q` exits 0 with no failures.

- [ ] 6. Commit on the feature branch.

      ```
      git checkout -b perf/2-budget-optimizer-quadratic
      git add src/agentos/optimizer.py tests/test_optimizer.py
      git commit -m "Optimize BudgetOptimizer.select to O(N^2)"
      ```
      Do NOT push. Do NOT touch main.

      Files: (git operations only)
      Verify: `git log --oneline -1` shows the commit message
      `Optimize BudgetOptimizer.select to O(N^2)` on branch `perf/2-budget-optimizer-quadratic`.

- [ ] 7. Write the final report to `.agents/tasks/optimizer-quadratic-report.md`.

      The report must cover all 10 items from the task spec:
      1. Original performance bottleneck (describe the O(N³) path with line numbers from the final file).
      2. Files modified (`src/agentos/optimizer.py`, `tests/test_optimizer.py`).
      3. Optimization strategy (incremental max_sim + orig_index map).
      4. Incremental similarity tracking explanation.
      5. Tie-breaking preservation explanation (orig_index preserves original pool order).
      6. Before-and-after similarity calculation counts (from the `test_similarity_calculations_scale_quadratically` output).
      7. Actual benchmark results (from the counting test with N=40).
      8. Regression tests added (list all 8 new test names).
      9. Full test-suite results (copy `pytest -q` output).
      10. Git branch and commit hash.

      Files: `.agents/tasks/optimizer-quadratic-report.md`
      Verify: file exists and is non-empty.

---

## Key implementation notes for the coder

### Exact change sequence in `optimizer.py` (dependency order)

The two data structures (`orig_index`, `max_sim`) must be initialized **after** the pool is
fully constructed (after the `for it in items:` loop that builds `pool`) and **before** the
`while pool:` loop. The `adjusted()` closure definition moves **inside** the while loop
unchanged in position but reads `max_sim` instead of iterating `selected`. The incremental
update block goes **after** `pool.remove(best)` and **before** `selected.append(best)`.

The incremental update runs after `pool.remove(best)` so `best` is not updated against
itself (which would be wrong — `best` is about to leave `pool`, and updating `max_sim[id(best)]`
is harmless but unnecessary since it will never be queried again). Running the update before
`selected.append(best)` means `adjusted(c)` for the next `max(pool, ...)` call will reflect
the similarity to `best` correctly.

### Reference implementation closure correctness

The `_adjusted` closure in `_reference_select` closes over `selected` by name. Because
`selected` is a list that is mutated in place and `_adjusted` is redefined at the top of
each `while` iteration (mimicking the original), the closure correctly reads the current
state of `selected` at call time — identical to the original behavior.

### Tie-breaking invariant

`orig_index` is built from `pool` **before** any items are removed. As items are removed via
`pool.remove(best)`, the indices in `orig_index` remain stable (they were captured at
construction time). This preserves the exact same relative ordering as `pool.index(it)` did
when `pool` was still at its original state at the moment of construction — but crucially,
`pool.index(it)` in the original recalculates the index in the **current** (shrinking) pool,
not the original pool. The two are therefore only equivalent if `orig_index` captures
the original pool order, which is exactly what the plan specifies.

**Important**: The original `pool.index(it)` returns the item's current position in the
shrinking pool, NOT its original position. So `orig_index[id(it)]` (original position) and
`-pool.index(it)` (current position) are NOT identical in general. The plan must use a
mapping that tracks **current** position, or the tie-breaking will differ from the original.

**Revised approach for orig_index**: Instead of capturing original indices, track current
pool positions. Since `pool.index(it)` is O(N), replace it with a dict that is updated as
items are removed:

```python
pool_pos: dict[int, int] = {id(it): i for i, it in enumerate(pool)}
```

After `pool.remove(best)` (and after the incremental sim update), rebuild positions:
```python
pool_pos = {id(it): i for i, it in enumerate(pool)}
```
This keeps positions current in O(N) per step (same as the original scan) but as a dict
lookup in the key function.

**Wait** — that defeats the purpose. Re-read the original more carefully:

```python
best = max(pool, key=lambda it: (adjusted(it), -pool.index(it)))
```

`pool.index(it)` is called only on the **winning** `it` (the result of `max()`), not on
every candidate during the comparison. Python's `max()` does call the key function on every
candidate to find the maximum, so `pool.index(it)` IS called on every candidate in `pool`
during each `max()` call — that is O(N) calls each O(N) = O(N²) per greedy step, O(N³) overall
for the tie-breaking alone (on top of the jaccard issue).

**The correct O(1) replacement** is to use a snapshot of positions taken at the START of each
greedy step (or at construction, since pool.index returns the CURRENT position within the
current pool). To match exactly: at the start of each `while pool:` iteration, build the
position snapshot, then use it in the key:

```python
# inside while pool:, before adjusted() and max()
pool_index_snap: dict[int, int] = {id(it): i for i, it in enumerate(pool)}
best = max(pool, key=lambda it: (adjusted(it), -pool_index_snap[id(it)]))
```

This is O(N) per iteration to build (same big-O as before but only one pass), and the
`-pool_index_snap[id(it)]` lookup in the key is O(1) instead of O(N). Total tie-breaking
cost drops from O(N²) per step to O(N) per step, contributing O(N²) total (down from O(N³)).

The plan above in step 2 Change D used `orig_index` (original order) — **replace** that with
a per-iteration snapshot `pool_index_snap` to preserve exact tie-breaking semantics.

### Revised Change A

Replace Change A in step 2 with:

Inside `while pool:`, at the top of the loop body (before `adjusted` and `max`):
```python
pool_index_snap: dict[int, int] = {id(it): i for i, it in enumerate(pool)}
```

Replace Change D:
```python
best = max(pool, key=lambda it: (adjusted(it), -pool_index_snap[id(it)]))
```

This correctly replaces `pool.index(it)` with an O(1) lookup while preserving exact semantics.
