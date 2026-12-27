# Issue #6 — Reject Boolean Coercion on Numeric Fields

## 1. Root Cause

Python's `bool` is a subclass of `int`. Pydantic v2 applies its own numeric coercion after field
validators run by default. Without a `mode="before"` validator, passing `True` to a `float` field
silently becomes `1.0` and `False` becomes `0.0`. The same applies to `int | None` fields like
`token_budget`. Non-finite floats (`nan`, `inf`, `-inf`) bypass Pydantic's `ge`/`le` constraints
because those constraints only run after type conversion, and `math.isnan(float('nan'))` is not
caught by range checks.

The fix is a `mode="before"` validator that runs before any coercion, checking for `bool` via
`isinstance(value, bool)` (before the `int` check, since `bool` subclasses `int`) and then
checking for non-finite values via `math.isfinite()`.

## 2. Files Modified

- `src/agentos/models.py`
- `tests/test_core.py`

## 3. Validators Implemented

### `ContextItem._reject_bool_and_nonfinite`

```python
@field_validator("score", "reliability", mode="before")
@classmethod
def _reject_bool_and_nonfinite(cls, value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("must not be a boolean")
    if isinstance(value, (int, float)) and not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value
```

Covers fields: `score` (`float | None`) and `reliability` (`float`).

### `ContextPlan._reject_bool_and_nonfinite`

```python
@field_validator("recency_weight", "token_budget", mode="before")
@classmethod
def _reject_bool_and_nonfinite(cls, value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("must not be a boolean")
    if isinstance(value, (int, float)) and not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value
```

Covers fields: `recency_weight` (`float`) and `token_budget` (`int | None`).

Both validators handle `None` automatically: `None` is neither a `bool` nor an `int`/`float`, so
neither branch triggers and the value passes through unchanged.

`import math` was added to the stdlib import block in `models.py`, before the third-party
`pydantic` imports.

## 4. Invalid Inputs Rejected

For each of the four fields (`score`, `reliability`, `recency_weight`, `token_budget`):

| Input | Reason |
|---|---|
| `True` | `isinstance(value, bool)` → `ValueError: must not be a boolean` |
| `False` | `isinstance(value, bool)` → `ValueError: must not be a boolean` |
| `float('nan')` | `not math.isfinite(value)` → `ValueError: must be a finite number` |
| `float('inf')` | `not math.isfinite(value)` → `ValueError: must be a finite number` |
| `float('-inf')` | `not math.isfinite(value)` → `ValueError: must be a finite number` |

## 5. Valid Inputs Preserved

- Positive integers (e.g. `1`, `100`, `500`)
- Zero (`0`)
- Negative numbers where the field permits them (none of these fields have a lower bound below 0,
  but the validator itself does not block negatives)
- Valid floats (e.g. `0.5`, `0.2`, `1.0`)
- `None` for `score` (`float | None`) and `token_budget` (`int | None`)
- Model defaults: `score=None`, `reliability=0.5`, `recency_weight=0.2`, `token_budget=None`
- Existing serialization and `model_dump()` behavior is unchanged

## 6. Regression Tests Added

Class `TestNumericFieldValidation` appended to `tests/test_core.py`:

| Test method | What it checks |
|---|---|
| `test_context_item_score_rejects_bool` | `score=True` and `score=False` both raise `ValueError` |
| `test_context_item_score_rejects_nonfinite` | `score=nan/inf/-inf` raises `ValueError` |
| `test_context_item_score_accepts_valid` | `score=None/0.0/0.5/1.0/0` all accepted |
| `test_context_item_reliability_rejects_bool` | `reliability=True/False` raises `ValueError` |
| `test_context_item_reliability_rejects_nonfinite` | `reliability=nan/inf/-inf` raises `ValueError` |
| `test_context_item_reliability_accepts_valid` | `reliability=0.0/0.5/1.0/0/1` all accepted |
| `test_context_plan_recency_weight_rejects_bool` | `recency_weight=True/False` raises `ValueError` |
| `test_context_plan_recency_weight_rejects_nonfinite` | `recency_weight=nan/inf/-inf` raises `ValueError` |
| `test_context_plan_recency_weight_accepts_valid` | `recency_weight=0.0/0.2/1.0/0/1` all accepted |
| `test_context_plan_token_budget_rejects_bool` | `token_budget=True/False` raises `ValueError` |
| `test_context_plan_token_budget_rejects_nonfinite` | `token_budget=nan/inf/-inf` raises `ValueError` |
| `test_context_plan_token_budget_accepts_valid` | `token_budget=None/0/1/100/500` all accepted |
| `test_context_item_defaults_round_trip` | Defaults `score=None`, `reliability=0.5` unchanged |
| `test_context_plan_defaults_round_trip` | Defaults `recency_weight=0.2`, `token_budget=None` unchanged |
| `test_context_item_content_unaffected` | `content` field unaffected by new validators |
| `test_context_plan_max_sources_unaffected` | `task_type` and `preferred_sources` unaffected |

## 7. Actual Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.2.0, pluggy-1.7.0
collected 81 items (tests/test_core.py)

81 passed in 0.45s

Full suite: 161 passed in 4.42s
```

Ruff: `All checks passed!`

Mypy: 1 pre-existing error in `src/agentos/policy.py` (missing `types-PyYAML` stubs, present
before this change and unrelated to it). No new mypy errors introduced.

## 8. Git Branch and Commit

- **Branch:** `fix/6-reject-bool-numeric-fields`
- **Commit:** `48ecc40 Reject boolean and non-finite numeric model values`
