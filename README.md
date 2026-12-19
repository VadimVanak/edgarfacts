# edgarfacts

**edgarfacts** is a Python package for extracting **SEC EDGAR XBRL company facts** and **filing submissions metadata** into clean, analysis-ready pandas DataFrames.

It is designed for **large-scale, reproducible data ingestion** and includes strict production-grade validation checks to detect silent extraction failures.

---

## Features

- Download and parse:
  - `companyfacts.zip` (XBRL facts)
  - quarterly Financial Statement Data Sets (`sub.txt`, `num.txt`)
  - bulk `submissions.zip`
  - individual filings as a fallback for missing facts
- Robust handling of:
  - US-GAAP taxonomy versions
  - amendments and amended filings
  - missing or late submissions
- Outputs **two stable pandas DataFrames**:
  - `df` — financial facts (`adsh`, `tag`, `start`, `end`, `value`)
  - `sub` — submission metadata (CIK, ticker, form, period, version, amendment flags)
- Uses `datetime64[s]` consistently (no unnecessary precision)
- Includes a strict **“emergency brake”** validation layer for production use

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/VadimVanak/edgarfacts.git
````
Python ≥ **3.9** is required.

---

## Basic Usage

```python
from edgarfacts import get_logger, extract_submissions_and_facts, check_submissions_and_facts

logger = get_logger()

# Run full extraction (can take significant time)
df, sub = extract_submissions_and_facts(logger)

# Run strict production checks (emergency brake)
check_submissions_and_facts(logger, df, sub)
```

If any integrity condition fails, an `AssertionError` is raised immediately.

---

## Debug / Testing Mode

Pass a list of tickers to limit extraction to those companies and read only
the two latest quarterly Financial Statement Data Sets. This example runs
the original two-company debug sample.

```python
df, sub = extract_submissions_and_facts(logger, ticker_list=["msft", "nvda"])
```

Ticker matching is case-insensitive. Omit `ticker_list` or pass `None` for a
normal run. An empty list selects no companies.

---

## Output DataFrames (Stable Contract)

### `df` — Facts

| column | dtype         |
| ------ | ------------- |
| adsh   | int64         |
| tag    | category      |
| start  | datetime64[s] |
| end    | datetime64[s] |
| value  | float64       |

### `sub` — Submissions

| column         | dtype         |
| -------------- | ------------- |
| adsh           | int64         |
| cik            | int64         |
| sic            | int64         |
| form           | object        |
| period         | datetime64[s] |
| accepted       | datetime64[s] |
| version        | int64         |
| amendment_adsh | int64         |
| is_amended     | bool          |
| ticker         | category      |

**These schemas are guaranteed not to change without a major version bump.**

---

## Validation Philosophy

Even with unit tests, real-world EDGAR extraction can fail due to:

* partial downloads
* upstream format changes
* silent parsing issues

For this reason, `check_submissions_and_facts` is intended for **production use** and acts as an **emergency brake**:

* size checks
* dtype checks
* range checks
* known reference filings
* known SEC edge cases

If something goes wrong, the pipeline stops loudly.

---

## Transforms (Future Work)

The `edgarfacts.transforms` namespace is reserved for **post-extraction transformations** such as:

* aggregation
* reshaping
* feature engineering
* filtering

Transforms are intentionally kept **independent** from extraction and validation logic.

---


## Documentation

- External API reference: `docu/public-api.md`
- Internal maintenance guide: `docu/internal-maintenance.md`

---

## License

MIT License.

---

## Disclaimer

This project is not affiliated with or endorsed by the U.S. Securities and Exchange Commission (SEC).
Users are responsible for complying with SEC fair-access policies, including proper User-Agent identification and rate limits.

```

### Apply saved formula rules

Load a trusted JSON export from `save_applicability_json` once and reuse the plan across calls.

```python
from edgarfacts import build_base_figures_v2, get_logger, load_applicability_json

plan = load_applicability_json("rules.json")
figures, submissions = build_base_figures_v2(
    get_logger(), facts_df, sub_df, outlier_df,
    relevant_tags=["GrossProfit", "Revenues"],
    applicability_plan=plan,
)
```

Include the taxonomy `version` in `sub_df` and supply `sic` when available. Missing SIC stays missing. Each filing and date interval runs independently. The plan can use inputs outside `relevant_tags` and filters the output after completing all stages. Omit `relevant_tags` to retain all tags. Pass `applicability_plan=None` to skip formula computation.

Newly trained LightGBM rules use the signed formula estimate (`arc_value`) and a Boolean `arc_near_zero` indicator (`abs(arc_value) < 1.0`) after the tag missingness indicators and before SIC. The estimate uses the source figures available at the start of the stage. The exported `uses_arc_value` and `uses_arc_near_zero` flags preserve this layout. Older plans still load with their original features. Retrain and export rules to use the new input.

### Learn rules by reporting interval

`learn_formula_applicability_v2` accepts facts with columns `adsh`, `tag`, `start`, `end`, and `value`. It returns diagnostics, filled figures, and a computed mask. The figures and mask use an `(adsh, start, end)` index. Rows missing either date are excluded. V2 assigns one synthetic accession per distinct interval and calls `learn_formula_applicability` with that interval’s SIC and taxonomy version. Different intervals from one filing can now land on opposite sides of the train/test split.

```python
from edgarfacts import learn_formula_applicability_v2

diagnostics, figures, computed = learn_formula_applicability_v2(
    tag_depths, facts_df, sub_df, relevant_tags, formulas_df=formula_ranges
)
```

When the dense figures and mask would exceed 4 GiB and the input row count
is less than a quarter of the matrix cell count, the learner stores only
present values and returns pandas sparse columns (NaN for absent values,
False for uncomputed cells). This mode bypasses `scratch_dir`. Avoid converting
the whole result to dense arrays on memory-constrained machines.

For smaller or denser results, `scratch_dir="/path/to/local/disk"` optionally
backs the figures and mask with temporary files. These require 9 bytes per
interval × tag cell and remain allocated while the returned arrays are live.
Training features, models and input data still require RAM.

Both applicability learners trace dependencies backward from `relevant_tags`
before allocating figures or fitting models. They check an intermediate rule
only where a later stage can use its result. Disjoint retained version ranges
are trained separately, so each must meet the training and validation thresholds.
Export repeats the dependency check using only accepted rules and their fitted models.

### Choose a prediction threshold

Both learners and `build_base_figures_v2` accept `min_prediction_probability`
from 0 to 1 (default 0.5). A LightGBM score must exceed the threshold for
validation and filling. Constant-True rules remain applicable.

The JSON export records the training threshold. To use it at inference,
pass `min_prediction_probability=plan.min_prediction_probability` alongside
`applicability_plan=plan`. Omitting the argument always uses 0.5. Older
plans report 0.5. Changing the runtime threshold only affects exported rules.

### Keep lower-quality fills separate

Both learners accept `conditional_min_test_accuracy` and `conditional_min_precision`.
For example, use standard thresholds of 0.85 and 0.97 and conditional thresholds
of 0.75 and 0.90. A rule that fails standard acceptance but meets both conditional
thresholds gets status `conditionally_accepted`. Omitted thresholds inherit their
standard counterparts. Rules still need sufficient training positives, test
observations and a defined precision. Conditional rules never fill training data.
The JSON exporter stores them under `conditional_rules` for requested targets.

```python
figures, submissions = build_base_figures_v2(
    logger, facts_df, sub_df, outlier_df,
    relevant_tags=relevant_tags, applicability_plan=plan,
    min_prediction_probability=0.8,
    conditional_min_prediction_probability=0.6,
)
```

In this example, standard rules scoring above 0.8 participate in subsequent
stages. Scores above 0.6 through 0.8 are held for cells that remain missing.
Conditional rules run last and must score above 0.6. If the lower cutoff is
omitted, conditional rules use the standard cutoff and no lower-scoring
standard proposals are kept. Constant-True models bypass the score check.
Fallbacks never serve as arithmetic inputs or model features. Standard fills
take priority, then lower-scoring standard proposals, then conditional rules.

V2 returns an integer `is_computed` column. Use explicit comparisons when filtering.

| Code | Meaning |
| --- | --- |
| 0 | Reported figure |
| 1 | Standard arc or inferred quarter |
| 2 | Lower-probability or conditionally accepted fill |

Use `figures.loc[figures.is_computed.ne(0)]` for all computed figures or
`figures.loc[figures.is_computed.eq(2)]` for fallbacks alone.
