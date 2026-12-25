# edgarfacts Public API Reference

This document describes every function exposed at the top-level package import path:

```python
import edgarfacts
```

Specifically, these names are exported by `src/edgarfacts/__init__.py`:

* `get_logger`
* `extract_submissions_and_facts`
* `check_submissions_and_facts`
* `check_build_base_figures_selected_results`
* `build_base_figures`
* `build_base_figures_v2`
* `transform_and_pivot_figures`
* `check_pivot_figures`
* `build_statement_formulas`
* `learn_formula_applicability`
* `learn_formula_applicability_v2`
* `learn_formula_applicability_v2_debug`
* `save_applicability_json`
* `load_applicability_json`

---

## Quick import example

```python
from edgarfacts import (
    get_logger,
    extract_submissions_and_facts,
    check_submissions_and_facts,
    check_build_base_figures_selected_results,
    build_base_figures,
    build_base_figures_v2,
    transform_and_pivot_figures,
    check_pivot_figures,
    build_statement_formulas,
    learn_formula_applicability,
    learn_formula_applicability_v2,
    learn_formula_applicability_v2_debug,
    save_applicability_json,
    load_applicability_json,
)
```

---

## 1) `get_logger(...)`

**Source module:** `edgarfacts.logging_utils`

```python
def get_logger(
    name: str = "edgarfacts",
    level: int | str = logging.INFO,
    stream: TextIO | None = None,
    fmt: str = "%(message)s",
    datefmt: str | None = None,
    propagate: bool = False,
) -> logging.Logger: ...
```

Creates and returns a configured `logging.Logger`.

### What it does

* Adds exactly one `StreamHandler` for the target stream.
* Defaults to `sys.stdout`, which is suitable for notebooks and batch jobs.
* Accepts logging level as int or string (for example, `"INFO"`).
* Sets `logger.propagate` (default `False`) to reduce duplicated root-logger output.

### Typical usage

```python
logger = get_logger(level="INFO")
logger.info("Pipeline started")
```

---

## 2) `extract_submissions_and_facts(...)`

**Source module:** `edgarfacts.extract.pipeline`

```python
def extract_submissions_and_facts(logger, ticker_list=None, prev_df=None, prev_sub=None): ...
```

Main extraction entry point. Downloads/parses SEC EDGAR sources and returns the two core datasets.

### Parameters

* `logger`: logger instance, typically from `get_logger()`.
* `ticker_list` accepts a list of ticker symbols, such as `["AAPL", "msft"]`.
  The default `None` runs normal extraction. A list selects matching companies
  case-insensitively and limits quarterly data sets to the latest two. If the
  list is empty or no tickers match, a fresh run returns two empty dataframes.
* Supply both `prev_df` (facts) and `prev_sub` (submissions) for an incremental
  run. The ticker list limits new filings and preserves existing rows.

### Returns

Tuple `(df, sub)`:

* `df`: facts dataframe with core columns such as:

  * `adsh`, `tag`, `start`, `end`, `value`
* `sub`: submissions dataframe with filing metadata, including versioning and amendment information

### Notes

* Both modes read the SEC [ticker list](https://www.sec.gov/include/ticker.txt).
  Incremental runs also retain distinct ticker and CIK pairs from `prev_sub`
  for CIKs absent from that list. The first SEC mapping wins for each listed CIK.
* For unknown CIKs in the [master index](https://www.sec.gov/Archives/edgar/full-index/master.idx),
  extraction tries 10-Q, 10-K and amended filings until it finds a valid
  `dei:TradingSymbol` or filing filename prefix. The latter is a heuristic.
  The logger reports the candidate count, progress every ten CIKs, newly
  discovered CIKs sharing a known symbol and any unresolved CIKs.
* Selecting one ticker includes all matching CIKs. Multiple submissions can
  share an accession number (`adsh`). Facts are deduplicated on all five fact columns.
* Both modes supplement missing submission metadata from the packaged
  `extra_sub.csv`. The ticker filter applies to these additions even when a
  symbol is absent from the current SEC ticker list. Existing accession
  numbers take precedence.
* A full run attempts to retrieve missing figures for the combined submissions.
  An incremental run adds historical metadata even if there are no new bulk
  filings. It leaves historical facts unchanged.

---

## 3) `check_submissions_and_facts(...)`

**Source module:** `edgarfacts.validation.checks`

```python
def check_submissions_and_facts(logger, df: pd.DataFrame, sub: pd.DataFrame) -> None: ...
```

Runs the package’s production integrity checks on extracted raw data.

### Parameters

* `logger`: logger used by check routines.
* `df`: facts dataframe.
* `sub`: submissions dataframe.

### Behavior

* Delegates to internal submission checks and figure checks.
* Raises `AssertionError` on integrity failures.

---

## 4) `check_build_base_figures_selected_results(...)`

**Source module:** `edgarfacts.validation.checks`

```python
def check_build_base_figures_selected_results(df: pd.DataFrame, sub: pd.DataFrame) -> None: ...
```

Deterministic validation for outputs of `build_base_figures`.

### Parameters

* `df`: figures dataframe output from `build_base_figures`.

  * Supports either:

    * legacy columns: `value1..value4`
    * current columns: `reported_figure`, `quarterly_figure`, `reported_figure_py`, `quarterly_figure_py`
* `sub`: enriched submissions output from `build_base_figures`, including reporting-window fields used by the checks

### Behavior

* Verifies known reference rows are present.
* Raises:

  * `ValueError` if expected figure columns are missing
  * `AssertionError` if expected records are not found

---

## 5) `build_base_figures(...)`

**Source module:** `edgarfacts.transforms.figures`

```python
def build_base_figures(
    logger,
    facts_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    *,
    outlier_workers: int | None = None,
    use_process_pool: bool = True,
    apply_arcs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]: ...
```

Builds the canonical base figures table from raw facts and enriches submissions with inferred reporting windows.

### Parameters

* `logger`: logger instance.
* `facts_df`: raw facts table, requiring columns:

  * `adsh`, `tag`, `start`, `end`, `value`
* `sub_df`: submissions table, requiring at least:

  * `adsh`, `cik`, `period`, `accepted`, `amendment_adsh`, `is_amended`
* `outlier_workers`: optional worker count for outlier correction.
* `use_process_pool`: whether outlier correction uses process-based parallelism.
* `apply_arcs`: whether to apply US-GAAP calculation arcs to fill computable missing tags.

### Returns

Tuple `(figures_df, sub_enriched_df)`:

#### `figures_df`

Columns include:

* `adsh`, `tag`
* `reported_figure`, `quarterly_figure`
* `reported_figure_py`, `quarterly_figure_py`
* `is_computed`
* `is_instant`

`is_instant` is a boolean flag indicating whether the row originated from:

* an **instant** fact (`True`), meaning `start == end`
* a **duration** fact (`False`), meaning `start != end`

This distinction is important because downstream transformations apply arithmetic reconstruction only to duration facts.

#### `sub_enriched_df`

Submissions plus inferred reporting windows:

* `start_rep`, `end_rep`, `start_q`, `end_q`
* `start_rep_py`, `end_rep_py`, `start_q_py`, `end_q_py`

### Pipeline highlights

* Normalizes dtypes.
* Canonicalizes and merges amendments.
* Removes contradictory duplicates.
* Corrects outliers and removes extreme values.
* Separates instant and non-instant facts.
* Computes non-instant and instant period values.
* Combines both into one canonical figures table.
* Stamps each output row with `is_instant`.
* Optionally applies taxonomy arcs at the end.

### Important semantics

* **Duration facts** can later be arithmetically transformed into quarterly and annual values.
* **Instant facts** are not arithmetically reconstructed in the same way; they are primarily copied or matched across filings.

---

## 5a) `build_base_figures_v2(...)`

```python
figures_df, sub_enriched_df = build_base_figures_v2(
    logger, facts_df, sub_df, outlier_df, relevant_tags=None, applicability_plan=None,
    shares_outstanding_tag="EntityCommonStockSharesOutstanding",
    arcs_df=None, min_prediction_probability=0.5,
    conditional_min_prediction_probability=None,
)
```

Use the inputs described for `build_base_figures` and include `ticker` in `sub_df`.
V2 discards facts unless `1900-01-01 <= start <= end < 2101-01-01`.
It copies missing facts to amendments and removes contradictory duplicates.
It then matches corrections on `adsh`, `tag`, `start`, and `end`.
A numeric `true_value` replaces the fact's value, including zero.
A matching `NaN` removes the fact. Supply one distinct `true_value` per key
or an empty table with the five required columns. V2 skips automatic outlier
detection and magnitude filtering.

Pass a list, NumPy array, or pandas Series as `relevant_tags` to select tags.
`None` keeps all tags and an empty collection selects none.

### Quarter selection

V2 groups filings by ticker across CIK changes. A prior CIK can therefore
supply the earlier total for a quarter. Check shared symbols for unrelated
issuers before relying on this continuity.

For each ticker and distinct submission period, V2 counts duration facts ending
on the period date or any of the six preceding days. It uses the most frequent
end date, breaking ties in favor of the latest date. If there are no matches,
it keeps the submission period date.

Each window starts the day after the previous adjusted end. For example, March 31
and June 30 give a window from April 1 through June 30. V2 keeps windows where
the end minus the start is 84–95 days. A duration must match both dates.
An instant must match the window end, except for `shares_outstanding_tag`.

For shares outstanding, V2 keeps the reported instant with the latest `end`
per `adsh` after corrections and `relevant_tags` filtering. It preserves the
actual date even if the filing has no valid window. Two filings that report
shares on the same date each keep their own count.

For a missing duration, V2 can subtract two year-to-date totals for the same
ticker, tag and year-to-date start. The current total must span 96–375 days,
start on a valid window start and end on the target window end. The previous
total must end one day before the target window starts. In the example above,
the previous total must end March 31. A reported quarter always takes priority.

For each ticker, tag, start and end, V2 prefers a filing whose period equals
the end, then the latest earlier period. It uses the latest acceptance to
break ties or when neither match exists. This also applies when choosing
between previous totals.

### `build_base_figures_v2_debug(...)`

This variant prints arc traces. Pass the keyword-only argument
`report_tags=["Assets", "Liabilities"]` to print only arcs targeting those tags.
Omit it or use `None` to trace all targets. An empty list suppresses arc traces.
The filter applies to both learned plans and explicit rules. All intermediate
computations and both returned dataframes remain unchanged.

### Optional formula arcs

Leave both `applicability_plan` and `arcs_df` at `None` to skip arcs. Supply
only one of them. The logger reports when computation starts and its progress.
The last three parameters in the example above are keyword-only.

#### Learned rules

Pass the result of `load_applicability_json` as `applicability_plan`.
V2 applies rules within each `(adsh, start, end)` after YTD subtraction.
It filters `relevant_tags` **after** applying the plan so intermediate tags
remain available. For shared accessions, V2 resolves `version` and `sic`
independently. A field without a unique non-null value becomes missing.
A missing version cannot match a version range. SIC may be missing.

For a scored rule, let `p` be the predicted probability, `T` be
`min_prediction_probability` and `L` be `conditional_min_prediction_probability`.
Both thresholds must satisfy `0 <= L <= T <= 1`. Omitting `L` sets it to `T`.

| Rule | Probability | Result |
| --- | --- | --- |
| Standard | `p > T` | May supply later stages |
| Standard | `L < p <= T` | Deferred fill |
| Conditional | `p > L` | Deferred fill |
| Either | `p <= L` | No fill |

Rules that always predict applicability skip scoring. Conditional rules run
after the standard stages. Deferred fills only populate remaining gaps and
never supply another rule. With only `T` specified, conditional rules in the
plan can still produce deferred fills.

#### Explicit rules

Pass `arcs_df="built-in"`
to use the [packaged formulas](../src/edgarfacts/transforms/compute/arcs.csv)
or supply a DataFrame with the same columns. Both modes use `sub_df["version"]`
to select rules from `version_from` through `version_to`, inclusive.

For example, this rule computes assets when both components are present.

```python
arcs_df = pd.DataFrame(
    [(2008, 2025, "Assets-AssetsCurrent-AssetsNoncurrent", "Assets",
      "[AssetsCurrent,AssetsNoncurrent]")],
    columns=["version_from", "version_to", "formula", "selected_tag", "true_paths"],
)
```

Each formula sums to zero. V2 solves for `selected_tag` using only values with
the same `adsh`, `start`, and `end`. An instant (`start == end`) and a quarter
ending on that date stay separate. Formulas run after YTD subtraction and
before filing selection. Reported targets take priority across filings.

In `true_paths`, commas combine conditions, `~` requires absence, and `|`
separates alternatives. The target counts as present when checking a path.
An empty cell disables the rule. `[]` accepts any path. At least one source
must have a value. Other missing sources count as zero. Computed values can
supply subsequent formulas.

With `arcs_df`, V2 returns tags listed in `selected_tag` plus the latest
reported shares outstanding per filing.
The earlier `relevant_tags` filter applies to inputs, so include any source
tags needed by the formulas.

### Returns

* `figures_df` has columns `adsh`, `tag`, `start`, `end`, `value`, and `is_computed`.
  Quarters inferred from YTD totals use the current total's `adsh`.
  `is_computed` is an `int8` with three possible values.

  | Value | Meaning |
  | --- | --- |
  | 0 | Reported value, including supplied corrections |
  | 1 | Quarter inferred from YTD totals or standard formula result |
  | 2 | Deferred fill from a lower probability or conditional rule |

  When arcs run, filing selection prefers 0 over 1 and 1 over 2.
  Instants have `start == end`.
* `sub_enriched_df` retains input rows whose `adsh` appears in the figures.
  Its additional `start` column corresponds to the submission's own ticker and
  period. It is `NaT` if that period has no valid window.

Use `build_base_figures` for the wide input required by `transform_and_pivot_figures`.

---

## 6) `transform_and_pivot_figures(...)`

**Source module:** `edgarfacts.transforms.pivotize.pivotize`

```python
def transform_and_pivot_figures(
    figures: pd.DataFrame,
    submissions: pd.DataFrame,
    *,
    tol_days: int = 10,
    match_form_family: bool = True,
    logger=None,
) -> pd.DataFrame: ...
```

High-level transformation and pivot pipeline producing a wide, model-ready dataset.

### Parameters

* `figures`: base figures dataframe from `build_base_figures`
* `submissions`: enriched submissions dataframe from `build_base_figures`
* `logger` optionally receives progress messages via `.info()` or as a callable.
* `tol_days`: tolerance window in days when matching prior-year or related filings
* `match_form_family`: if `True`, prior-year matching prefers the same SEC form family, for example:

  * `10-Q ↔ 10-Q`
  * `10-K ↔ 10-K`

### Returns

A pivoted dataframe merged with interval-enriched submissions metadata.

### What it does

It performs four figure transformations before pivoting:

1. Fill missing quarterly figures where possible
2. Fill missing prior-year values from shifted prior-year filings
3. Compute current-year annual values
4. Add prior-year annual values from shifted filings

Then it enriches submissions with annual and quarterly interval metadata and pivots figures wide by tag.

### Duration-aware behavior

This function is **type-aware** through `figures.is_instant`:

#### For duration rows (`is_instant == False`)

* Quarterly values may be reconstructed using filing sequence arithmetic.
* Current-year annual values may be reconstructed using:

  * current reported value
  * previous 10-K
  * previous-year corresponding value

#### For instant rows (`is_instant == True`)

* No subtraction/addition-based quarterly reconstruction is performed.
* Current-year annual values are only set directly for 10-K filings.
* Prior-year values may still be copied from shifted filings when available.

This prevents invalid arithmetic on balance-sheet-like point-in-time figures.

### Output characteristics

The pivoted output contains flattened tag-value columns with suffixes:

* quarterly current: `_q`
* quarterly prior-year: `_q_py`
* annual current: `_a`
* annual prior-year: `_a_py`

Examples:

* `Revenues_q`
* `Revenues_a`
* `Assets_a`
* `CashAndCashEquivalentsAtCarryingValue_q_py`

### Submission interval enrichment

The returned dataframe also includes interval metadata derived from submissions, including:

* annual interval fields:

  * `start_a`, `end_a`
  * `start_a_py`, `end_a_py`
* quarterly interval fields:

  * `start_q`, `end_q`
  * `start_q_py`, `end_q_py`

These intervals may be imputed when missing, using filing relationships established during transformation.

---

## 7) `check_pivot_figures(...)`

**Source module:** `edgarfacts.validation.checks`

```python
def check_pivot_figures(df: pd.DataFrame) -> None: ...
```

Sanity-checks a pivoted figures dataframe using known reference values.

### Parameters

* `df`: pivoted dataframe expected to contain tag-suffixed columns such as `Revenues_a`

### Behavior

* Validates specific reference values from known filings.
* Raises `AssertionError` if any expected value is missing or mismatched.

---

## 8) `build_statement_formulas()`

```python
statement_tags, formula_ranges, formulas_df = build_statement_formulas()
```

Downloads taxonomy calculation arcs for 2008–2025, excluding 2010. The
returned NumPy array preserves source order and duplicate tags.
`formula_ranges` maps each tag to its maximum depth. `formulas_df` contains
`version_from`, `version_to` and `formula`. Pass both objects to a learner.
The learner derives candidate arcs by solving a formula for a target tag.

## 9) `learn_formula_applicability(...)` and `learn_formula_applicability_v2(...)`

Choose the learner by the shape of the facts. Both have the same parameters.

| Function | Required `df` columns | Unit of computation and train/test split |
| --- | --- | --- |
| `learn_formula_applicability` | `adsh`, `tag`, `reported_figure` | Filing (`adsh`) |
| `learn_formula_applicability_v2` | `adsh`, `tag`, `start`, `end`, `value` | Interval (`adsh`, `start`, `end`) |

V2 assigns a synthetic accession to each complete interval and calls the
filing learner. Different intervals from one filing can land in different
splits. Both learners require `sub` columns `adsh`, `version` and `sic`.
Resolve conflicting version or SIC values per accession before training.
Provide one value per formula tag per unit. Model training requires at least
two eligible units. A plan with only mandatory-tag checks needs no split.

```python
applicability, filled_figures, computed_mask = learn_formula_applicability_v2(
    formula_ranges, df, sub, relevant_tags,
    formulas_df=formulas_df, special_formulas=None,
    min_true=10, min_test_accuracy=0.9, min_precision=0.95,
    min_prediction_probability=0.5,
    conditional_min_test_accuracy=None, conditional_min_precision=None,
    false_positive_weight=5.0, test_size=0.25, rtol=1e-5, atol=1e-4,
    n_estimators=100, learning_rate=0.1, max_depth=3, min_child_samples=20,
    random_state=0, n_jobs=1, scratch_dir=None,
)
```

`formulas_df` is required. All arguments from `formulas_df` onward are
keyword-only. Use a nonempty list of target names for `relevant_tags`.
The learner checks only arcs and version ranges that can supply those tags
directly or through later stages. It logs progress every 100 arcs.

### `learn_formula_applicability_v2_debug(...)`

Use this entry point to suppress progress logging for a single call. It accepts
the same arguments as `learn_formula_applicability_v2`, including `special_formulas`,
and returns the same diagnostics, filled figures and computed mask.

### Mandatory-tag checks

Both learners accept an optional `special_formulas` dictionary. For example,
`special_formulas={"Total-A-B-C": "B,C", "Net-Gross+Tax": ""}` makes B and C
optional in the first formula and every tag mandatory in the second.
Keys match formula strings exactly, including term order. Separate optional
tags with commas and no whitespace.

Only mandatory tags can be targets of these formulas. To fill Total, A must
be present. Missing B or C contributes zero, and a reported zero counts as
present. As with other arcs, at least one source must have a value.
The check bypasses fitting and probability thresholds. Diagnostics show
`status="mandatory_tags"` and list the required inputs in `mandatory_sources`.
JSON preserves these checks as standard rules. They respect version ranges
and stage ordering, so later stages can use their results.

### Training and acceptance

* The learner compares the computed value with a known target using `rtol`
  and `atol`. It requires at least `min_true` positive training examples and
  a nonempty test sample for the rule. `test_size` controls the held-out fraction.
* LightGBM uses tag missingness with the target treated as present, the
  computed value, `abs(computed_value) < 1.0` and SIC. `false_positive_weight`
  weights the negative class. All-positive training samples use a constant
  classifier. Scored predictions must exceed `min_prediction_probability`.
* Standard acceptance requires both minimum test accuracy and minimum
  precision. A rule that fails can qualify for conditional acceptance by
  meeting both conditional thresholds. Each omitted threshold inherits its
  standard counterpart. Leaving both unset disables conditional acceptance.

### Returns

1. `applicability` contains per-arc diagnostics, models, test metrics,
   `accepted`, `conditionally_accepted`, `status` and `n_filled`.
2. `filled_figures` contains values by tag, including standard fills.
   Conditional rules never fill training data.
3. `computed_mask` is a boolean table marking those fills.

The last two tables use the unit in the table above as their index. V2
restores the original interval labels. Large sparse results use pandas
sparse columns. For dense results, `scratch_dir` can back the tables with
temporary files when enough disk space is available.

## 10) `save_applicability_json(...)` and `load_applicability_json(...)`

```python
count = save_applicability_json(applicability, relevant_tags, filename)
plan = load_applicability_json(filename)
```

Supply the diagnostics dataframe, target list and a filename (`str` or
`Path`). Saving retains rules needed for the requested tags, including
dependencies, and returns the combined entry count for `rules` and
`conditional_rules`. The export includes model features and the training
probability threshold. All rows must use the same threshold.

Load a trusted export to compile an `ApplicabilityPlan`. The builder uses
its own probability arguments, so pass the training threshold explicitly
to reproduce a nondefault cutoff.

### Example from extracted facts to quarterly figures

This example assumes `facts_df` and `sub_df` from extraction have consistent
training metadata and unambiguous formula values. It supplies no corrections.

```python
import pandas as pd
import edgarfacts as ef

targets = ["Assets"]
_, depths, formulas = ef.build_statement_formulas()
diagnostics, _, _ = ef.learn_formula_applicability_v2(
    depths, facts_df, sub_df, targets, formulas_df=formulas,
    conditional_min_test_accuracy=0.85, conditional_min_precision=0.90,
)
ef.save_applicability_json(diagnostics, targets, "assets.json")
plan = ef.load_applicability_json("assets.json")
corrections = pd.DataFrame(columns=["adsh", "tag", "start", "end", "true_value"])
quarters, filings = ef.build_base_figures_v2(
    ef.get_logger(), facts_df, sub_df, corrections,
    relevant_tags=targets, applicability_plan=plan,
    conditional_min_prediction_probability=0.4,
)
```

---

## Suggested workflow

```python
from edgarfacts import (
    get_logger,
    extract_submissions_and_facts,
    check_submissions_and_facts,
    build_base_figures,
    check_build_base_figures_selected_results,
    transform_and_pivot_figures,
    check_pivot_figures,
)

logger = get_logger()

# 1) Extract raw datasets
facts_df, sub_df = extract_submissions_and_facts(logger)
check_submissions_and_facts(logger, facts_df, sub_df)

# 2) Build canonical base figures + enriched reporting windows
figures_df, sub_enriched_df = build_base_figures(logger, facts_df, sub_df)
check_build_base_figures_selected_results(figures_df, sub_enriched_df)

# 3) Produce pivoted wide dataset
pivot_df = transform_and_pivot_figures(figures_df, sub_enriched_df)
check_pivot_figures(pivot_df)
```

---

## Summary of core data contracts

### Base figures contract

`build_base_figures(...)` returns rows keyed by `(adsh, tag)` with numeric values in:

* `reported_figure`
* `quarterly_figure`
* `reported_figure_py`
* `quarterly_figure_py`

and flags:

* `is_computed`
* `is_instant`

### Pivot contract

`transform_and_pivot_figures(...)` returns one wide row per `adsh`, merging:

* submission metadata
* inferred annual/quarterly interval bounds
* pivoted tag-value features with suffixes `_q`, `_q_py`, `_a`, `_a_py`

### Modeling note

For downstream modeling, `is_instant` matters conceptually even though it is not preserved as a per-tag wide feature in the pivoted output. The transformation pipeline already uses it internally to avoid invalid arithmetic on instant facts.
