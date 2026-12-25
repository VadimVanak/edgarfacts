"""Load saved applicability rules once and execute them on V2 figure intervals."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .formula_arcs import _coefficients, _append_updates

if TYPE_CHECKING:
    from lightgbm import Booster


@dataclass(frozen=True)
class _Rule:
    start: int
    end: int
    target: int
    sources: list[int]
    weights: np.ndarray
    model: Booster | None
    mandatory_positions: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ApplicabilityPlan:
    # Feature columns are the leading columns of the working matrix.
    tags: tuple[str, ...]
    feature_count: int
    uses_sic: bool
    stages: tuple[tuple[_Rule, ...], ...]
    uses_arc_value: bool = False
    uses_arc_near_zero: bool = False
    min_prediction_probability: float = 0.5
    conditional_rules: tuple[_Rule, ...] = ()


def _validate_probability(value):
    if not 0 <= value <= 1:
        raise ValueError("min_prediction_probability must be between 0 and 1.")
    return float(value)


def _prediction_floor(standard, conditional):
    standard = _validate_probability(standard)
    if conditional is None:
        return standard
    if not 0 <= conditional <= standard:
        raise ValueError("conditional_min_prediction_probability must be between 0 and min_prediction_probability.")
    return float(conditional)


def load_applicability_json(filename: str | Path) -> ApplicabilityPlan:
    """Compile a trusted save_applicability_json export for build_base_figures_v2."""
    with Path(filename).open(encoding="utf-8") as file:
        data = json.load(file)
    features = data["feature_tags"]
    positions = {tag: i for i, tag in enumerate(features)}
    if len(positions) != len(features):
        raise ValueError("Duplicate feature tags.")
    uses_sic = data["uses_sic"]
    uses_arc_value = data.get("uses_arc_value", False)
    uses_arc_near_zero = data.get("uses_arc_near_zero", False)
    expected_count = len(features) + sum((uses_arc_value, uses_arc_near_zero, uses_sic))
    stages = defaultdict(list)
    models = {}

    def compile_rule(entry):
        start, end = entry["version_from"], entry["version_to"]
        if start > end:
            raise ValueError("Invalid version interval.")
        target = entry["selected_tag"]
        terms = _coefficients(entry["formula"])
        divisor = terms.pop(target, 0)
        if not divisor:
            raise ValueError(f"Missing or zero coefficient for target {target!r}.")
        target_index = positions.setdefault(target, len(positions))
        sources = [positions.setdefault(tag, len(positions)) for tag in terms]
        weights = np.array([-weight / divisor for weight in terms.values()])
        model = None
        mandatory = entry.get("mandatory_sources")
        required = None
        if mandatory is not None:
            if not set(mandatory).issubset(terms):
                raise ValueError(f"Invalid mandatory sources for {target!r}.")
            required = tuple(i for i, tag in enumerate(terms) if tag in mandatory)
        elif not entry["is_dummy"]:
            from lightgbm import Booster

            text = entry["model_text"]
            if not text:
                raise ValueError(f"Missing model for {target!r}.")
            if text not in models:
                model = Booster(model_str=text)
                if model.num_feature() != expected_count:
                    raise ValueError(f"Feature count mismatch for {target!r}.")
                models[text] = model
            model = models[text]
        return _Rule(start, end, target_index, sources, weights, model, required)

    def priority(entry):
        return entry["stage"], entry["order"]

    for entry in sorted(data["rules"], key=priority):
        stages[entry["stage"]].append(compile_rule(entry))
    conditional_rules = tuple(
        compile_rule(entry) for entry in sorted(data.get("conditional_rules", []), key=priority)
    )
    return ApplicabilityPlan(
        tuple(positions), len(features), uses_sic, tuple(map(tuple, stages.values())),
        conditional_rules=conditional_rules,
        uses_arc_value=uses_arc_value,
        uses_arc_near_zero=uses_arc_near_zero,
        min_prediction_probability=_validate_probability(data.get("min_prediction_probability", 0.5)),
    )


def _execute(
    plan, values, versions, sic, *, logger, batch_index, batch_count,
    min_prediction_probability, prediction_floor,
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
        for rule in stage:
            rows = np.flatnonzero(
                (versions >= rule.start) & (versions <= rule.end)
                & np.isnan(values[:, rule.target])
            )
            if not rows.size:
                continue
            inputs = values[np.ix_(rows, rule.sources)]
            missing = np.isnan(inputs)
            with np.errstate(over="ignore", invalid="ignore"):
                estimates = np.where(missing, 0.0, inputs) @ rule.weights
            valid = (~missing).any(axis=1) & np.isfinite(estimates)
            if rule.mandatory_positions:
                valid &= ~missing[:, rule.mandatory_positions].any(axis=1)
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
                if conditional:
                    accepted = scores > prediction_floor
                else:
                    accepted = scores > min_prediction_probability
                    low = (scores > prediction_floor) & ~accepted
                    if low.any():
                        deferred.append((rule.target, rows[low], estimates[low]))
                rows, estimates = rows[accepted], estimates[accepted]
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


def apply_applicability_plan(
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
        computed = _execute(
            plan, values, versions, sic,
            logger=logger, batch_index=batch_index, batch_count=len(offsets),
            min_prediction_probability=min_prediction_probability, prediction_floor=prediction_floor,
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
