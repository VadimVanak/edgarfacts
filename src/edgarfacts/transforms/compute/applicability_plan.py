"""Load saved applicability rules once and execute them on V2 figure intervals."""

from __future__ import annotations

import json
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


@dataclass(frozen=True)
class ApplicabilityPlan:
    # Feature columns are the leading columns of the working matrix.
    tags: tuple[str, ...]
    feature_count: int
    uses_sic: bool
    stages: tuple[tuple[_Rule, ...], ...]


def load_applicability_json(filename: str | Path) -> ApplicabilityPlan:
    """Compile a trusted save_applicability_json export for build_base_figures_v2."""
    with Path(filename).open(encoding="utf-8") as file:
        data = json.load(file)
    features = data["feature_tags"]
    positions = {tag: i for i, tag in enumerate(features)}
    if len(positions) != len(features):
        raise ValueError("Duplicate feature tags.")
    uses_sic = data["uses_sic"]
    stages = defaultdict(list)
    models = {}
    for entry in sorted(data["rules"], key=lambda r: (r["stage"], r["order"])):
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
        if not entry["is_dummy"]:
            from lightgbm import Booster

            text = entry["model_text"]
            if not text:
                raise ValueError(f"Missing model for {target!r}.")
            if text not in models:
                model = Booster(model_str=text)
                if model.num_feature() != len(features) + int(uses_sic):
                    raise ValueError(f"Feature count mismatch for {target!r}.")
                models[text] = model
            model = models[text]
        stages[entry["stage"]].append(_Rule(start, end, target_index, sources, weights, model))
    return ApplicabilityPlan(
        tuple(positions), len(features), uses_sic, tuple(map(tuple, stages.values()))
    )


def _execute(plan, values, versions, sic):
    computed = np.zeros(values.shape, dtype=bool)
    for stage in plan.stages:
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
            rows, estimates = rows[valid], estimates[valid]
            if not rows.size:
                continue
            if rule.model is not None:
                features = np.isnan(values[rows, :plan.feature_count]).astype(float)
                if rule.target < plan.feature_count:
                    features[:, rule.target] = 0
                if plan.uses_sic:
                    features = np.column_stack((features, sic[rows]))
                accepted = rule.model.predict(features, num_threads=1) > 0.5
                rows, estimates = rows[accepted], estimates[accepted]
            pending.append((rule.target, rows, estimates))

        # Commit in priority order only after all predictions have read the snapshot.
        for target, rows, estimates in pending:
            available = np.isnan(values[rows, target])
            values[rows[available], target] = estimates[available]
            computed[rows[available], target] = True
    return computed


def apply_applicability_plan(rows, sub, plan):
    """Run independent (filing, start, end) snapshots in bounded batches."""
    if not plan.stages:
        return rows
    if "version" not in sub:
        raise ValueError("sub_df requires version when applying an applicability plan.")
    meta = sub[["adsh", "version"]].astype({"adsh": "int64"})
    if plan.uses_sic:
        meta["sic"] = pd.to_numeric(sub["sic"]) if "sic" in sub else np.nan
    # Shared filings can have several companies. Resolve each field independently.
    grouped = meta.groupby("adsh", sort=False)
    meta = grouped.first().where(grouped.nunique() == 1)
    facts = rows.loc[rows["tag"].isin(plan.tags)].set_index("adsh")
    updates = []
    ids = facts.index.unique()
    for offset in range(0, len(ids), 5000):
        batch = facts.loc[ids[offset:offset + 5000]]
        wide = batch.set_index(["start", "end", "tag"], append=True)["value"].unstack("tag")
        values = wide.reindex(columns=plan.tags).to_numpy(dtype=float, copy=True, na_value=np.nan)
        aligned = meta.reindex(wide.index.get_level_values("adsh"))
        versions = aligned["version"].to_numpy(dtype=float, na_value=np.nan)
        sic = aligned["sic"].to_numpy(dtype=float, na_value=np.nan) if plan.uses_sic else None
        i, j = np.nonzero(_execute(plan, values, versions, sic))
        if i.size:
            update = wide.index.take(i).to_frame(index=False)
            update["tag"] = np.asarray(plan.tags, dtype=object)[j]
            update["value"] = values[i, j]
            update["is_computed"] = True
            updates.append(update)
    return _append_updates(rows, updates)
