"""
Build base figures from raw SEC company facts.

build_base_figures converts raw facts:

    facts_df: ['adsh','tag','start','end','value']

into a wide table:

    figures_df: ['adsh','tag',
                 'reported_figure','quarterly_figure',
                 'reported_figure_py','quarterly_figure_py',
                 'is_computed','is_instant']

and enriches submissions with inferred reporting windows:

    sub_enriched_df: sub_df + ['start_rep','end_rep','start_q','end_q',
                              'start_rep_py','end_rep_py','start_q_py','end_q_py']

build_base_figures_v2 applies supplied corrections and returns one row per
ticker, tag and reporting interval, including quarters inferred from YTD facts.
Shares outstanding use the latest instant per filing.

build_base_figures pipeline
---------------------------
1) Canonicalize amendments and dedupe so amended values override originals
2) Remove contradictory duplicates (same key, different value)
3) Correct common scaling outliers (per CIK)
4) Remove implausibly huge values except a whitelist of tags
5) Infer reporting windows and compute period values:
   - non-instant values -> value1..value4
   - instant values     -> value1..value4 at window end dates
6) Combine period + instant with deterministic priority
7) Stamp each output row with is_instant (bool)
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from edgarfacts.transforms import config
from .amendments import canonicalize_and_merge_amendments
from .outliers import remove_outliers_parallel
from .periods import infer_reporting_windows, compute_period_values, compute_instant_period_values

from edgarfacts.transforms.taxonomy.reader import read_taxonomy_arcs_many
from edgarfacts.transforms.compute.arcs_apply import apply_arcs_by_version
from edgarfacts.transforms.compute.applicability_plan import (
    ApplicabilityPlan, _prediction_floor, apply_applicability_plan,
)
from edgarfacts.transforms.compute.formula_arcs import apply_formula_arcs, read_builtin_arcs

import gc

def _ensure_facts_schema(facts_df: pd.DataFrame) -> None:
    req = {"adsh", "tag", "start", "end", "value"}
    missing = sorted(req - set(facts_df.columns))
    if missing:
        raise ValueError(f"facts_df missing required columns: {missing}")


def _ensure_sub_schema(sub_df: pd.DataFrame) -> None:
    req = {"adsh", "cik", "period", "accepted", "amendment_adsh", "is_amended"}
    missing = sorted(req - set(sub_df.columns))
    if missing:
        raise ValueError(f"sub_df missing required columns: {missing}")


def _normalize_fact_dtypes(
    facts_df: pd.DataFrame, *, filter_dates: bool = False
) -> pd.DataFrame:
    df = facts_df.copy()
    if filter_dates:
        # Second-resolution dates can exceed the range of later pandas joins.
        # Match the extraction and period bounds before processing amendments.
        for col in ("start", "end"):
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                date_format = "mixed" if int(pd.__version__.split(".")[0]) >= 2 else None
                df[col] = pd.to_datetime(df[col], format=date_format, errors="coerce")
        valid = (
            (df["start"] >= pd.Timestamp("1900-01-01"))
            & (df["end"] < pd.Timestamp("2101-01-01"))
            & (df["start"] <= df["end"])
        )
        if not valid.all():
            df = df.loc[valid].copy()
    df["adsh"] = pd.to_numeric(df["adsh"], errors="raise").astype("int64")
    # tag kept as-is (often category); avoid forcing to str here
    df["start"] = df["start"].astype(config.DATETIME_DTYPE)
    df["end"] = df["end"].astype(config.DATETIME_DTYPE)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    return df


def _remove_contradicting_values(facts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where the same (adsh, tag, start, end) appears with multiple values.
    Keep exact duplicates; drop conflicting duplicates entirely.
    """
    df = facts_df.copy()

    # Keep one copy of identical rows
    df = df.drop_duplicates(subset=["adsh", "tag", "start", "end", "value"])

    # Drop any key that appears with different values (keep=False drops all)
    df = df.drop_duplicates(subset=["adsh", "tag", "start", "end"], keep=False)

    return df


def _remove_huge_values(facts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter extreme absolute values except for a whitelist of tags.

    Memory notes:
    - NEVER cast 'tag' to str for the full column.
    - If tag is categorical, isin() stays compact.
    """
    df = facts_df

    # fast numeric mask; uses ndarray, minimal overhead
    v = df["value"].to_numpy(copy=False)
    mask_value_ok = np.abs(v) <= config.MAX_ABS_FIGURE_VALUE

    # whitelist mask without exploding categories into object strings
    tag_col = df["tag"]
    if pd.api.types.is_categorical_dtype(tag_col):
        # ensure whitelist values are in the same "representation" as categories
        # (categories are strings in your pipeline)
        mask_whitelist = tag_col.isin(config.LARGE_VALUE_TAG_WHITELIST)
    else:
        # do NOT astype(str); just compare directly
        mask_whitelist = tag_col.isin(config.LARGE_VALUE_TAG_WHITELIST)

    keep = mask_value_ok | mask_whitelist.to_numpy(copy=False)

    # boolean indexing returns a view-like slice; copy to detach downstream if needed
    return df.loc[keep].copy()


def build_base_figures(
    logger,
    facts_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    *,
    outlier_workers: Optional[int] = None,
    use_process_pool: bool = True,
    apply_arcs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build base figures (reported/quarterly/prior-year) from raw facts and submissions.

    Returns
    -------
    figures_df:
        ['adsh','tag','reported_figure','quarterly_figure',
         'reported_figure_py','quarterly_figure_py',
         'is_computed','is_instant']
    sub_enriched_df:
        sub_df + reporting window columns (start/end for 4 enums)
    """
    _ensure_facts_schema(facts_df)
    _ensure_sub_schema(sub_df)

    # Preserve tag categories if categorical
    tag_categories = None
    if "tag" in facts_df.columns and pd.api.types.is_categorical_dtype(facts_df["tag"]):
        tag_categories = facts_df["tag"].cat.categories

    # 0) Normalize dtypes
    facts = _normalize_fact_dtypes(facts_df)

    # 1) Amendments: canonicalize + dedupe to allow amended override
    facts = canonicalize_and_merge_amendments(facts, sub_df)
    gc.collect()
    logger.info("Amendments processed")

    # 2) Remove contradictory duplicates
    facts = _remove_contradicting_values(facts)

    # 3) Outlier correction (requires cik in sub_df)
    facts, n_out = remove_outliers_parallel(
        facts, sub_df, logger, workers=outlier_workers, use_process_pool=use_process_pool
    )

    # 4) Remove huge values
    facts = _remove_huge_values(facts)
    logger.info("Huge values removed")

    facts = facts[["adsh", "tag", "start", "end", "value"]].copy()
    facts["start"] = facts["start"].astype("datetime64[s]")
    facts["end"] = facts["end"].astype("datetime64[s]")

    facts_inst = facts[facts["start"] == facts["end"]]
    facts_non = facts[facts["start"] != facts["end"]]
    del facts
    gc.collect()

    # 5) Infer reporting windows
    windows = infer_reporting_windows(facts_non[["adsh", "tag", "start", "end"]], sub_df)
    gc.collect()

    # 6) Compute non-instant period values and enrich sub
    period_values, sub_enriched = compute_period_values(facts_non, sub_df, windows)
    period_values = period_values.copy()
    period_values["is_instant"] = False
    del facts_non
    gc.collect()
    logger.info("Non-instant values computed")

    # 7) Compute instant period values (start==end) using window end dates
    inst_values = compute_instant_period_values(facts_inst, windows)
    inst_values = inst_values.copy()
    inst_values["is_instant"] = True
    del facts_inst
    gc.collect()
    logger.info("Instant values computed")

    # 8) Combine with deterministic priority: non-instant first, then instants
    combined = (
        pd.concat([period_values.assign(_prio=1), inst_values.assign(_prio=2)], ignore_index=True)
        .sort_values(["adsh", "tag", "_prio"], kind="mergesort")
        .drop_duplicates(subset=["adsh", "tag"], keep="first")
        .drop(columns="_prio")
    )

    # 9) Rename to final wide schema + flags
    figures = combined.rename(
        columns={
            "value1": "reported_figure",
            "value2": "quarterly_figure",
            "value3": "reported_figure_py",
            "value4": "quarterly_figure_py",
        }
    ).copy()

    figures["is_computed"] = False

    # Enforce dtypes
    figures["adsh"] = pd.to_numeric(figures["adsh"], errors="raise").astype("int64")
    # NOTE: errors="coerce" converts non-numeric tokens to NaN (not 0.0).
    # Missing figures should remain NaN so downstream steps can distinguish
    # absent values from explicit zeros in SEC submissions.
    figures["reported_figure"] = pd.to_numeric(figures["reported_figure"], errors="coerce").astype("float64")
    figures["quarterly_figure"] = pd.to_numeric(figures["quarterly_figure"], errors="coerce").astype("float64")
    figures["reported_figure_py"] = pd.to_numeric(figures["reported_figure_py"], errors="coerce").astype("float64")
    figures["quarterly_figure_py"] = pd.to_numeric(figures["quarterly_figure_py"], errors="coerce").astype("float64")
    figures["is_computed"] = figures["is_computed"].astype(bool)
    figures["is_instant"] = figures["is_instant"].astype(bool)

    # Optional: restore tag categorical dtype if input was categorical and output lost it
    if tag_categories is not None and not pd.api.types.is_categorical_dtype(figures["tag"]):
        figures["tag"] = pd.Categorical(figures["tag"], categories=tag_categories)

    # Ensure window datetimes in sub_enriched are seconds
    for c in [
        "start_rep",
        "end_rep",
        "start_q",
        "end_q",
        "start_rep_py",
        "end_rep_py",
        "start_q_py",
        "end_q_py",
    ]:
        if c in sub_enriched.columns:
            sub_enriched[c] = pd.to_datetime(sub_enriched[c]).astype(config.DATETIME_DTYPE)

    if "is_instant" in sub_enriched.columns:
        sub_enriched["is_instant"] = sub_enriched["is_instant"].astype(bool)

    # 10) Apply calculation arcs at the end (fills missing tags, marks is_computed=True)
    if apply_arcs:
        logger.info("Loading US-GAAP calculation arcs")
        arcs = read_taxonomy_arcs_many([2008, 2009] + list(range(2011, 2026)))

        logger.info("Applying calculation arcs")
        figures = apply_arcs_by_version(
            figures_df=figures,
            sub_df=sub_enriched,   # needed for adsh->version mapping
            arcs_df=arcs,
            logger=logger,
        )

        # Re-enforce flag dtypes after arcs
        if "is_computed" in figures.columns:
            figures["is_computed"] = figures["is_computed"].astype(bool)
        if "is_instant" in figures.columns:
            figures["is_instant"] = figures["is_instant"].astype(bool)

    return figures, sub_enriched


_FIGURE_KEY = ["ticker", "tag", "start", "end"]


def build_base_figures_v2(
    logger,
    facts_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    relevant_tags: Optional[Union[list[str], np.ndarray, pd.Series]] = None,
    applicability_plan: Optional[ApplicabilityPlan] = None,
    shares_outstanding_tag: str = "EntityCommonStockSharesOutstanding",
    *,
    arcs_df: Optional[Union[pd.DataFrame, str]] = None,
    min_prediction_probability: float = 0.5,
    conditional_min_prediction_probability: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build figures and enriched submissions using supplied outlier corrections.

    Ignore facts with missing or invalid dates, dates outside 1900–2100,
    or a start after the end. Instants with equal dates remain valid.

    After amendment processing and conflict removal, match facts on
    (adsh, tag, start, end). A matching true_value replaces the fact value,
    or removes the fact if missing. Unmatched facts retain their values.

    LightGBM rules require a score strictly above min_prediction_probability.
    Pass a plan from load_applicability_json to fill missing figures before
    filtering to relevant_tags. None skips formulas. The legacy arcs_df keyword
    still accepts a formula table or "built-in" with its original filtering.
    Return adsh, tag, start, end, value and is_computed
    (0 reported, 1 YTD or standard formula, 2 lower-quality fallback), plus the contributing
    submissions with a start one day after the ticker's prior adjusted period.

    For shares_outstanding_tag, keep the latest reported instant per adsh
    after input filtering, regardless of quarter windows or formula selection.
    """
    _prediction_floor(min_prediction_probability, conditional_min_prediction_probability)
    _ensure_facts_schema(facts_df)
    _ensure_sub_schema(sub_df)
    if "ticker" not in sub_df:
        raise ValueError("sub_df missing required columns: ['ticker']")
    if applicability_plan is not None:
        if arcs_df is not None:
            raise ValueError("Supply only one of applicability_plan and arcs_df.")
        if not isinstance(applicability_plan, ApplicabilityPlan):
            raise TypeError("Expected a plan from load_applicability_json.")
    if isinstance(arcs_df, str):
        if arcs_df != "built-in":
            raise ValueError("The only supported arcs_df string is 'built-in'.")
        arcs_df = read_builtin_arcs()
    elif arcs_df is not None and not isinstance(arcs_df, pd.DataFrame):
        raise TypeError("arcs_df must be a DataFrame, 'built-in', or None.")
    keys = ["adsh", "tag", "start", "end"]
    missing = sorted(set(keys + ["true_value"]) - set(outlier_df.columns))
    if missing:
        raise ValueError(f"outlier_df missing required columns: {missing}")

    facts = _normalize_fact_dtypes(facts_df, filter_dates=True)

    # 1) Copy missing facts to amendments before applying filing-specific corrections.
    facts = canonicalize_and_merge_amendments(facts, sub_df)
    gc.collect()
    logger.info("Amendments processed")

    # 2) Remove contradictory duplicates
    facts = _remove_contradicting_values(facts)

    # 3) Apply the supplied corrections before inferring reporting windows.
    if not outlier_df.empty:
        corrections = outlier_df[keys + ["true_value"]].astype(
            {
                "adsh": "int64",
                "start": config.DATETIME_DTYPE,
                "end": config.DATETIME_DTYPE,
                "true_value": "float64",
            }
        )
        corrections = corrections.drop_duplicates().set_index(keys, verify_integrity=True)["true_value"]

        # A missing key (-1) must stay distinct from a matched NaN.
        positions = corrections.index.get_indexer(pd.MultiIndex.from_arrays([facts[k] for k in keys]))
        matched = positions >= 0
        facts.loc[matched, "value"] = corrections.to_numpy()[positions[matched]]
        if corrections.hasnans:
            facts = facts.loc[~matched | facts["value"].notna()]
        del corrections, positions, matched
    logger.info("Corrections applied")    

    if relevant_tags is not None and applicability_plan is None:
        facts = facts.loc[facts["tag"].isin(relevant_tags)]
    facts = facts[keys + ["value"]].dropna(subset=["value"])

    # All filings contribute dates, even those with no surviving facts.
    filings = sub_df[["adsh", "ticker", "period", "accepted"]].copy()
    filings["adsh"] = filings["adsh"].astype("int64")
    filings["period"] = filings["period"].astype(config.DATETIME_DTYPE)
    filings["accepted"] = pd.to_datetime(filings["accepted"])
    facts = facts.merge(filings.drop_duplicates(), on="adsh", how="inner")
    windows = _quarter_windows(filings, facts)
    logger.info("Quarter windows computed")    

    # Cover-page share counts can be dated after the reporting period.
    # Keep them per filing, even when two filings share the same instant.
    shares = facts.loc[facts["tag"] == shares_outstanding_tag, keys + ["value"]]
    shares = (
        shares.loc[shares["start"] == shares["end"]]
        .sort_values("end", ascending=False)
        .drop_duplicates("adsh")
        .assign(is_computed=np.int8(0))
    )

    # Each valid end has exactly one quarter start for this ticker.
    candidates = facts.merge(
        windows[["ticker", "end", "start"]].rename(columns={"start": "quarter_start"}),
        on=["ticker", "end"],
    )
    instant = candidates["start"] == candidates["end"]
    quarterly = candidates["start"] == candidates["quarter_start"]
    reported = candidates.loc[instant | quarterly, facts.columns].copy()
    reported["is_computed"] = False

    days = (candidates["end"] - candidates["start"]).dt.days
    current = candidates.loc[days.between(96, 375)].merge(
        windows[["ticker", "start"]], on=["ticker", "start"]
    )
    del candidates, instant, quarterly, days

    computed = _infer_quarters(facts, current, reported)
    del facts, current
    rows = pd.concat([reported, computed], ignore_index=True)
    del reported, computed
    columns = keys + ["value", "is_computed"]
    use_arcs = applicability_plan is not None or arcs_df is not None
    if use_arcs:
        logger.info("Starting arc computation")
        # Keep each filing's sources together until its formulas have run.
        rows = rows[columns].drop_duplicates(keys)
        if applicability_plan is not None:
            rows = apply_applicability_plan(
                rows, sub_df, applicability_plan, logger=logger,
                min_prediction_probability=min_prediction_probability,
                conditional_min_prediction_probability=conditional_min_prediction_probability,
            )
            if relevant_tags is not None:
                rows = rows.loc[rows["tag"].isin(relevant_tags)]
                shares = shares.loc[shares["tag"].isin(relevant_tags)]
        else:
            rows = apply_formula_arcs(rows, sub_df, arcs_df, logger=logger)
        rows = rows.merge(filings.drop_duplicates(), on="adsh")
    rows["is_computed"] = rows["is_computed"].astype("int8")
    selected = _best_filings(rows, prefer_reported=use_arcs)
    # Leave formula inputs unchanged, then replace window-based share counts.
    other_tags = ~selected["tag"].isin([shares_outstanding_tag])
    figures = selected.loc[other_tags, columns].reset_index(drop=True)
    if not shares.empty:
        # Formula results may have added tag categories.
        shares["tag"] = shares["tag"].astype(figures["tag"].dtype)
        figures = pd.concat([figures, shares], ignore_index=True)
    logger.info("Figures computed")    
    
    keep = filings["adsh"].isin(figures["adsh"])
    sub_enriched = sub_df.loc[keep].copy()
    starts = windows.set_index(["ticker", "period"])["start"]
    periods = pd.MultiIndex.from_frame(filings.loc[keep, ["ticker", "period"]])
    sub_enriched["start"] = starts.reindex(periods).array
    return figures, sub_enriched


def _quarter_windows(filings: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    counts = (
        facts.loc[facts["start"] != facts["end"], ["ticker", "end"]]
        .groupby(["ticker", "end"], observed=True, sort=False)
        .size()
    )
    periods = filings[["ticker", "period"]].drop_duplicates().sort_values(["ticker", "period"])
    # Search backward from the period date. The first maximum wins ties, including all zeros.
    offsets = np.arange(7, dtype="timedelta64[D]")
    frequencies = []
    for offset in offsets:
        keys = pd.MultiIndex.from_arrays([periods["ticker"], periods["period"] - offset])
        frequencies.append(counts.reindex(keys, fill_value=0).to_numpy())

    # Keep the original period for the submission lookup.
    periods["end"] = periods["period"] - offsets[np.argmax(frequencies, axis=0)]
    previous_end = periods.groupby("ticker", observed=True)["end"].shift()
    periods["start"] = previous_end + np.timedelta64(1, "D")
    days = (periods["end"] - periods["start"]).dt.days
    return periods.loc[days.between(84, 95)]


def _best_filings(rows: pd.DataFrame, *, prefer_reported: bool = False) -> pd.DataFrame:
    """Prefer reported values, then the latest eligible period and acceptance."""
    # Later periods all rank equally below exact and earlier matches.
    eligible = rows["period"].where(rows["period"] <= rows["end"])
    priority = ["_eligible", "accepted", "adsh"]
    ascending = [False, False, False]
    if prefer_reported:
        priority.insert(0, "is_computed")
        ascending.insert(0, True)
    return (
        rows.assign(_eligible=eligible)
        .sort_values(priority, ascending=ascending, na_position="last")
        .drop_duplicates(_FIGURE_KEY)
        .drop(columns="_eligible")
    )


def _infer_quarters(
    facts: pd.DataFrame,
    current: pd.DataFrame,
    reported: pd.DataFrame,
) -> pd.DataFrame:
    """Subtract the previous YTD total only for missing ticker/tag quarters."""
    if current.empty:
        return reported.iloc[:0]

    # A directly reported quarter in any filing takes precedence. Instants
    # sharing its end date do not count as a reported duration.
    quarter_key = ["ticker", "tag", "end"]
    direct = reported.loc[reported["start"] != reported["end"], quarter_key]
    current = current.loc[
        ~pd.MultiIndex.from_frame(current[quarter_key]).isin(pd.MultiIndex.from_frame(direct))
    ].copy()
    current["previous_end"] = current["quarter_start"] - pd.Timedelta(days=1)
    current = current.loc[current["start"] < current["previous_end"]]
    if current.empty:
        return reported.iloc[:0]

    # The previous total can be a single quarter. Look it up in all corrected
    # facts and resolve competing filings before joining to avoid a cross product.
    lookup = ["ticker", "tag", "start", "previous_end"]
    needed = current[lookup].drop_duplicates().rename(columns={"previous_end": "end"})
    previous = _best_filings(facts.merge(needed, on=_FIGURE_KEY))
    previous = previous[_FIGURE_KEY + ["value"]].rename(
        columns={"end": "previous_end", "value": "previous_value"}
    )
    computed = current.merge(previous, on=lookup)
    computed["value"] = computed["value"] - computed["previous_value"]
    computed["start"] = computed["quarter_start"]
    computed["is_computed"] = True
    return computed[reported.columns]
