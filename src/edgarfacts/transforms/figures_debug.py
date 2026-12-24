"""Temporary debug copies for tracing V2 arc application."""

from __future__ import annotations

import gc
import logging
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from . import config
from .amendments import canonicalize_and_merge_amendments
from .compute.applicability_plan import ApplicabilityPlan, _prediction_floor
from .compute.formula_arcs import (
    _ARC_COLUMNS,
    _KEY,
    _append_updates,
    _compile_rules,
    _parse_rules,
    _rule_tags,
    read_builtin_arcs,
)
from .figures import (
    _best_filings,
    _ensure_facts_schema,
    _ensure_sub_schema,
    _infer_quarters,
    _normalize_fact_dtypes,
    _quarter_windows,
    _remove_contradicting_values,
)


# Temporary debug entry point.
def build_base_figures_v2_debug(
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
    Temporary debug copy of build_base_figures_v2 with arc tracing.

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
    print(windows.to_csv())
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
    print(rows[rows['tag'].eq("RevenueFromContractWithCustomerExcludingAssessedTax")].to_csv())
    del reported, computed
    columns = keys + ["value", "is_computed"]
    use_arcs = applicability_plan is not None or arcs_df is not None
    if use_arcs:
        logger.info("Starting arc computation")
        # Keep each filing's sources together until its formulas have run.
        rows = rows[columns].drop_duplicates(keys)
        if applicability_plan is not None:
            rows = _apply_applicability_plan_debug(
                rows, sub_df, applicability_plan, logger=logger,
                min_prediction_probability=min_prediction_probability,
                conditional_min_prediction_probability=conditional_min_prediction_probability,
            )
            if relevant_tags is not None:
                rows = rows.loc[rows["tag"].isin(relevant_tags)]
                shares = shares.loc[shares["tag"].isin(relevant_tags)]
        else:
            rows = _apply_formula_arcs_debug(rows, sub_df, arcs_df, logger=logger)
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


# Temporary debug copies for model-based arcs.
def _execute_debug(
    plan, values, versions, sic, *, logger, batch_index, batch_count,
    min_prediction_probability, prediction_floor, row_keys,
):
    computed = np.zeros(values.shape, dtype=np.int8)
    deferred = []
    stages = plan.stages + ((plan.conditional_rules,) if plan.conditional_rules else ())
    stage_count = len(stages)
    total = batch_count * stage_count
    interval = (total + 9) // 10
    for stage_number, stage in enumerate(stages, start=1):
        conditional = stage_number > len(plan.stages)
        pending = []
        for step, rule in enumerate(stage, start=1):
            prefix = (
                f"[arc debug] target={plan.tags[rule.target]} stage={stage_number} "
                f"step={step} batch={batch_index + 1}"
            )
            in_range = (versions >= rule.start) & (versions <= rule.end)
            target_missing = np.isnan(values[:, rule.target])
            rows = np.flatnonzero(in_range & target_missing)
            if not rows.size:
                reason = "target already present" if in_range.any() else "no matching version"
                print(f"{prefix} model not called: {reason}")
                continue
            inputs = values[np.ix_(rows, rule.sources)]
            missing = np.isnan(inputs)
            with np.errstate(over="ignore", invalid="ignore"):
                estimates = np.where(missing, 0.0, inputs) @ rule.weights
            has_source = (~missing).any(axis=1)
            finite = np.isfinite(estimates)
            if not has_source.all():
                print(f"{prefix} model not called: no source values ({(~has_source).sum()} intervals)")
            nonfinite = has_source & ~finite
            if nonfinite.any():
                print(f"{prefix} model not called: non-finite estimate ({nonfinite.sum()} intervals)")
            valid = has_source & finite
            rows, estimates = rows[valid], estimates[valid]
            if not rows.size:
                continue
            if rule.model is not None:
                features = np.isnan(values[rows, :plan.feature_count]).astype(float)
                if rule.target < plan.feature_count:
                    features[:, rule.target] = 0
                inputs = [features]
                if plan.uses_arc_value:
                    inputs.append(estimates)
                if plan.uses_arc_near_zero:
                    inputs.append(np.abs(estimates) < 1.0)
                if plan.uses_sic:
                    inputs.append(sic[rows])
                features = np.column_stack(inputs)
                scores = rule.model.predict(features, num_threads=1)
                for row, score in zip(rows, scores):
                    adsh, start, end = row_keys[row]
                    print(
                        f"{prefix} adsh={adsh} start={start} end={end} "
                        f"probability={float(score)!r}"
                    )
                if conditional:
                    accepted = scores > prediction_floor
                else:
                    accepted = scores > min_prediction_probability
                    low = (scores > prediction_floor) & ~accepted
                    if low.any():
                        deferred.append((rule.target, rows[low], estimates[low]))
                rows, estimates = rows[accepted], estimates[accepted]
            else:
                print(f"{prefix} model not called: dummy rule ({rows.size} intervals)")
            if rows.size:
                proposals = deferred if conditional else pending
                proposals.append((rule.target, rows, estimates))

        # Commit in priority order only after all predictions have read the snapshot.
        for target, rows, estimates in pending:
            available = np.isnan(values[rows, target])
            values[rows[available], target] = estimates[available]
            computed[rows[available], target] = 1

        completed = batch_index * stage_count + stage_number
        if completed % interval == 0 or completed == total:
            logger.info(
                f"Arc computation {100 * completed // total}% complete "
                f"(batch {batch_index + 1}/{batch_count}, stage {stage_number}/{stage_count})"
            )
    # No prediction reads a fallback, even through a missingness feature.
    for target, rows, estimates in deferred:
        available = np.isnan(values[rows, target])
        values[rows[available], target] = estimates[available]
        computed[rows[available], target] = 2
    return computed


def _apply_applicability_plan_debug(
    rows, sub, plan, *, logger=logging.getLogger(__name__), min_prediction_probability: float = 0.5,
    conditional_min_prediction_probability: float | None = None,
):
    """Run independent (filing, start, end) snapshots in bounded batches."""
    prediction_floor = _prediction_floor(min_prediction_probability, conditional_min_prediction_probability)
    rows = rows.astype({"is_computed": "int8"}, copy=False)
    if not plan.stages and not plan.conditional_rules:
        logger.info('Skipping arc computation because the plan has no rules')
        return rows
    if "version" not in sub:
        raise ValueError("sub_df requires version when applying an applicability plan.")
    meta = sub[["adsh", "version"]].astype({"adsh": "int64"})
    if plan.uses_sic:
        meta["sic"] = pd.to_numeric(sub["sic"]) if "sic" in sub else np.nan
    # Shared filings can have several companies. Resolve each field independently.
    grouped = meta.groupby("adsh", sort=False)
    meta = grouped.first().where(grouped.nunique() == 1)
    facts = rows.loc[rows["tag"].isin(plan.tags) & rows["is_computed"].ne(2)].set_index("adsh")
    updates = []
    ids = facts.index.unique()
    offsets = range(0, len(ids), 5000)
    if not offsets:
        logger.info("Skipping arc computation because no facts match the plan")
    for batch_index, offset in enumerate(offsets):
        batch = facts.loc[ids[offset:offset + 5000]]
        wide = batch.set_index(["start", "end", "tag"], append=True)["value"].unstack("tag")
        values = wide.reindex(columns=plan.tags).to_numpy(dtype=float, copy=True, na_value=np.nan)
        aligned = meta.reindex(wide.index.get_level_values("adsh"))
        versions = aligned["version"].to_numpy(dtype=float, na_value=np.nan)
        sic = aligned["sic"].to_numpy(dtype=float, na_value=np.nan) if plan.uses_sic else None
        computed = _execute_debug(
            plan, values, versions, sic,
            logger=logger, batch_index=batch_index, batch_count=len(offsets),
            min_prediction_probability=min_prediction_probability, prediction_floor=prediction_floor,
            row_keys=wide.index,
        )
        i, j = np.nonzero(computed)
        if i.size:
            update = wide.index.take(i).to_frame(index=False)
            update["tag"] = np.asarray(plan.tags, dtype=object)[j]
            update["value"] = values[i, j]
            update["is_computed"] = computed[i, j]
            updates.append(update)
    if updates and rows["is_computed"].eq(2).any():
        # A repeated call may replace a previous fallback with a stronger value.
        keys = ["adsh", "tag", "start", "end"]
        replaced = pd.MultiIndex.from_frame(pd.concat(updates, ignore_index=True)[keys])
        rows = rows.loc[~(rows["is_computed"].eq(2) & pd.MultiIndex.from_frame(rows[keys]).isin(replaced))]
    return _append_updates(rows, updates)


# Temporary debug copies for legacy true_paths arcs.
def _apply_sequence_debug(values, present, compiled, *, tags, stage, batch):
    # Later rules can unlock earlier ones. Each successful pass fills at least one cell.
    pass_number = 0
    while True:
        pass_number += 1
        changed = False
        for step, (target, sources, weights, paths) in enumerate(compiled, start=1):
            print(
                f"[arc debug] target={tags[target]} stage={stage} step={step} "
                f"batch={batch} pass={pass_number} model not called: legacy true_paths rule"
            )
            if present[:, target].all():
                continue
            applicable = np.zeros(len(values), dtype=bool)
            for required, missing in paths:
                applicable |= present[:, required].all(axis=1) & ~present[:, missing].any(axis=1)

            rows = np.flatnonzero(
                applicable & ~present[:, target] & present[:, sources].any(axis=1)
            )
            if not rows.size:
                continue
            inputs = values[np.ix_(rows, sources)]
            inputs[np.isnan(inputs)] = 0.0
            computed = inputs @ weights
            finite = np.isfinite(computed)
            values[rows[finite], target] = computed[finite]
            present[rows[finite], target] = True
            changed |= bool(finite.any())
        if not changed:
            break


def _compute_batch_debug(batch: pd.DataFrame, tags, compiled, batch_number) -> pd.DataFrame:
    # Each row represents one filing and one exact interval, including instants.
    wide = batch.set_index(_KEY[1:], append=True)["value"].unstack("tag")
    values = wide.reindex(columns=tags).to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    present = ~np.isnan(values)
    originally_missing = ~present

    # Finish each sequence before exposing its results to lower sequences.
    for stage, rules in enumerate(compiled, start=1):
        _apply_sequence_debug(values, present, rules, tags=tags, stage=stage, batch=batch_number)

    rows, columns = np.nonzero(originally_missing & present)
    updates = wide.index.take(rows).to_frame(index=False)
    updates["tag"] = np.asarray(tags, dtype=object)[columns]
    updates["value"] = values[rows, columns]
    updates["is_computed"] = True
    return updates


def _apply_formula_arcs_debug(
    facts_df: pd.DataFrame,
    submissions_df: pd.DataFrame,
    arcs_df: pd.DataFrame,
    *,
    batch_size: int = 5_000,
    logger: logging.Logger = logging.getLogger(__name__),
) -> pd.DataFrame:
    """Return selected tags, filling missing values within each (adsh, start, end)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if facts_df.duplicated(_KEY).any():
        raise ValueError("facts_df must have one row per (adsh, start, end, tag).")
    missing = sorted(set(_ARC_COLUMNS) - set(arcs_df))
    if missing:
        raise ValueError(f"arcs_df missing required columns: {missing}")
    if "version" not in submissions_df:
        raise ValueError("sub_df requires version when applying formula arcs.")

    submissions = submissions_df[["adsh", "version"]].astype({"adsh": "int64"}).drop_duplicates()
    if submissions["adsh"].duplicated().any():
        raise ValueError("submissions_df has conflicting versions for an adsh.")

    output = facts_df.loc[facts_df["tag"].isin(arcs_df["selected_tag"].dropna())].copy()
    rules = list(_parse_rules(arcs_df))
    needed = facts_df["tag"].isin(_rule_tags(rules))
    facts = facts_df.loc[needed, _KEY + ["value"]].set_index("adsh")
    filings = submissions.loc[submissions["adsh"].isin(facts.index)]
    groups = []
    for version, group in filings.groupby("version", sort=False, observed=True):
        active = [rule for rule in rules if rule[0] <= version <= rule[1]]
        if active:
            groups.append((group["adsh"].to_numpy(), active))

    total = sum((len(ids) + batch_size - 1) // batch_size for ids, _ in groups)
    interval = max(1, (total + 9) // 10)
    logger.info(f"Applying formula arcs in {total} batches")
    completed = 0
    updates = []
    for ids, active in groups:
        tags, compiled = _compile_rules(active)
        for offset in range(0, len(ids), batch_size):
            batch = facts.loc[ids[offset : offset + batch_size]]
            computed = _compute_batch_debug(batch, tags, compiled, completed + 1)
            if not computed.empty:
                updates.append(computed)
            completed += 1
            if completed % interval == 0 or completed == total:
                logger.info(f"Formula arcs: {completed}/{total} batches complete")

    return _append_updates(output, updates)
