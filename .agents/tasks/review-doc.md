# BudgetOptimizer.select() — O(N³) → O(N²) optimization

This change replaces the O(N³) greedy selection loop in `BudgetOptimizer.select()` with an O(N²) incremental approach. The core problem was that at each greedy step, `adjusted()` recomputed Jaccard similarity against every previously selected item for every remaining candidate; with N items and K selections, that's O(K × N) per step and O(K² × N) total — cubic in the common case where K grows with N. A second bottleneck, `pool.index(it)` inside the `max()` key, added another O(N) scan per candidate per step. The fix maintains a `max_sim` dict keyed by object identity and rebuilds a per-iteration index snapshot in O(N). Both changes are surgical — the selection logic, tie-breaking semantics, token-budget enforcement, and output ordering are identical to the original.

Watch for: (1) **confirmed** — the update ordering is correct: `pool.remove(best)` runs before the `max_sim` update loop, then `selected.append(best)` runs after. (2) **confirmed** — the pinned-item backfill is present and covers the case where `selected` is non-empty when the greedy loop starts. (3) **possible** — `pool_index_snap` is rebuilt from `fitting` (the post-budget-filter pool), which matches the exact list that `pool.index()` would have operated on in the original; semantically identical, but worth noting as the one place where pool state has two names in the same iteration.

**Verdict**: APPROVED

---

## High-level view

The incremental similarity tracking (`max_sim`) is the structural heart of the change. Each entry records the highest Jaccard score a candidate has accumulated against all previously selected items. After each selection the loop walks only the remaining candidates and runs one Jaccard call each — O(remaining) per step instead of O(remaining × selected). The backfill block before the `while` loop ensures pinned items already in `selected` are accounted for before the first greedy step, reproducing the behavior of the original `adjusted()` closure which read from the live `selected` list.

The `pool_index_snap` dict replaces `pool.index()` for tie-breaking. The snapshot is taken after the budget filter narrows `pool` to `fitting`, so its indices exactly mirror what `pool.index()` would have returned at that point in the original. The key function is otherwise unchanged, so equal-score ties resolve in the same order.

The `_reference_select` function in the test file is a faithful verbatim copy of the original algorithm. It uses `_tokens_mod.jaccard` instead of a local reference so that `unittest.mock.patch("agentos.tokens.jaccard", ...)` intercepts its calls correctly when the benchmark counts them. The benchmark test with N=400 confirms a ~24× call reduction and asserts both that `opt_calls ≤ N*(N-1)//2` and that the ratio exceeds K/4, giving a mechanically verified complexity gap rather than a wall-clock threshold.

---

<details>
<summary>Issues (1)</summary>

1. **Duplicate commit on branch** — `git log` shows two commits with the message "Optimize BudgetOptimizer.select to O(N^2)" (`15ba54a` and `d714548`). This is cosmetic and does not affect correctness, but the branch should be cleaned up (interactive rebase or squash) before the PR is merged to keep the history legible.

</details>

---

<details>
<summary>Details</summary>

## Update ordering and the max_sim invariant

The critical invariant is: when `adjusted(it)` is called for candidate `it` during a given iteration, `max_sim[id(it)]` reflects the maximum Jaccard similarity of `it` against every item in `selected` at that moment. The diff shows:

```python
pool.remove(best)
# --- update loop runs here, iterating pool (best is already gone) ---
for c in pool:
    new_sim = jaccard(term_sets[id(c)], term_sets[id(best)])
    if new_sim > max_sim[id(c)]:
        max_sim[id(c)] = new_sim
selected.append(best)   # best enters selected AFTER the update
```

This ordering is confirmed correct. `best` is removed from `pool` before the loop so it cannot update its own `max_sim`. `selected.append(best)` runs after the loop so the update reflects `best` being newly selected. At the top of the next iteration, `max_sim` is fully consistent with the now-updated `selected`.

## Pinned-item backfill

The original `adjusted()` was a closure over the live `selected` list. When the greedy loop started, `selected` already contained any pinned items. The optimized `adjusted()` reads from `max_sim` instead, so it would miss pinned-item similarity if `max_sim` were initialized to all zeros. The backfill block:

```python
for already in selected:
    for c in pool:
        s = jaccard(term_sets[id(c)], term_sets[id(already)])
        if s > max_sim[id(c)]:
            max_sim[id(c)] = s
```

runs after the pinned loop completes and before `while pool:`, making `max_sim` consistent with the original state. `test_pinned_item_similarity_backfilled` covers this directly with `mmr_lambda=0.9`, which amplifies any divergence.

## Tie-breaking equivalence

The original key was `(adjusted(it), -pool.index(it))` where `pool.index(it)` scanned the already-filtered list. The optimized key is `(adjusted(it), -pool_index_snap[id(it)])` where `pool_index_snap` is built from the identical filtered list immediately before the `max()` call. `test_equal_score_candidates_deterministic` verifies identical ordering between the two implementations on a 10-item equal-score pool.

## Reference implementation fidelity

`_reference_select` reconstructs the original algorithm as a standalone function, not a monkey-patch of `BudgetOptimizer.select`. The `_adjusted` closure captures `selected` by reference (the live list, matching the original), uses `_tokens_mod.jaccard` for patchability, and calls `pool.index(it)` directly in the `max()` key. One minor deviation: the reference hardcodes a fallback `now` of `datetime(2026, 12, 1, 9, 0)` instead of calling `datetime.now()`. This doesn't affect equivalence testing because all tests pass an explicit `now` value (`NOW` from `conftest`), so the fallback is never exercised in practice.

## Complexity verification

The benchmark patches `agentos.optimizer.jaccard` for the optimized path and `agentos.tokens.jaccard` for the reference path. With N=400 and K=50 items selected:

| Path | Calls | Bound |
|---|---|---|
| Optimized | 18,725 | ≤ 79,800 (N*(N-1)//2) |
| Reference | 450,800 | — |

The optimized count is well below the O(N²) bound. The ~24× reduction matches the K/4 ≥ 12.5 guard in the test (`ratio = 24.1`). The assertion `opt_calls ≤ N*(N-1)//2` is a strict quadratic ceiling; a cubic regression would blow through it.

## Test coverage

The `TestOptimizerQuadratic` class adds nine tests covering output equivalence (25 items, 15 items, 400 items), deterministic tie-breaking, identical-content Jaccard=1.0 items, empty pool, budget boundary rejection, input-order determinism, and the pinned-item backfill case. All pre-existing tests are present and unmodified.

</details>

---

<details>
<summary>File map</summary>

- `src/agentos/optimizer.py` — added `max_sim` incremental tracking, pinned-item backfill, `pool_index_snap` per-iteration snapshot, restructured update ordering in the greedy loop
- `tests/test_optimizer.py` — added `_reference_select` reference implementation and `TestOptimizerQuadratic` class with nine regression and benchmark tests
- `.agents/tasks/optimizer-quadratic-report.md` — new report file, not a source change

Full diff: `git diff main...HEAD`

</details>
