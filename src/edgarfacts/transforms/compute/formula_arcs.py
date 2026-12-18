"""Versioned formula arcs for the long-form figures produced by V2."""

from __future__ import annotations

import logging
import re
from importlib.resources import files

import numpy as np
import pandas as pd

_KEY = ["adsh", "start", "end", "tag"]
_ARC_COLUMNS = ["version_from", "version_to", "formula", "selected_tag", "true_paths"]
_TERM = re.compile(r"([+-])(?:(\d+)\*)?([^+\-*\s]+)")
_PATH = re.compile(r"\[([^\[\]]*)\]")


def read_builtin_arcs() -> pd.DataFrame:
    with files(__package__).joinpath("arcs.csv").open("rb") as source:
        return pd.read_csv(source)


def _coefficients(formula: str) -> dict[str, int]:
    expression = formula if formula.startswith(("+", "-")) else "+" + formula
    terms = list(_TERM.finditer(expression))
    if not terms or "".join(m.group() for m in terms) != expression:
        raise ValueError(f"Invalid formula: {formula!r}")

    coefficients = {}
    for match in terms:
        sign, magnitude, tag = match.groups()
        weight = int(magnitude or 1) * (-1 if sign == "-" else 1)
        coefficients[tag] = coefficients.get(tag, 0) + weight
    return {tag: weight for tag, weight in coefficients.items() if weight}


def _paths(text: str, target: str, coefficients: dict[str, int]):
    for clause in text.split("|"):
        match = _PATH.fullmatch(clause.strip())
        if match is None:
            raise ValueError(f"Invalid true_paths: {text!r}")

        required, missing = set(), set()
        if match.group(1).strip():
            for term in match.group(1).split(","):
                term = term.strip()
                tag = term.removeprefix("~")
                if tag not in coefficients:
                    raise ValueError(f"Unknown tag {tag!r} in true_paths: {text!r}")
                (missing if term.startswith("~") else required).add(tag)

        # The paths were trained with the target treated as reported.
        if target not in missing and not required & missing:
            required.discard(target)
            yield required, missing


def _parse_rules(arcs_df: pd.DataFrame):
    # Custom rule tables predating sequence form a single group.
    sequence = pd.to_numeric(arcs_df.get("sequence", pd.Series(1, index=arcs_df.index)))
    if sequence.isna().any() or (sequence % 1 != 0).any():
        raise ValueError("Formula arc sequence must contain integers.")
    rows = arcs_df[_ARC_COLUMNS].assign(sequence=sequence)
    for first, last, formula, target, text, level in rows.itertuples(index=False, name=None):
        if pd.isna(text) or not text.strip():
            continue
        coefficients = _coefficients(formula)
        if target not in coefficients:
            raise ValueError(f"Target {target!r} is absent from formula {formula!r}.")
        paths = list(_paths(text, target, coefficients))
        target_weight = coefficients.pop(target)
        if paths and coefficients:
            weights = np.array([-weight / target_weight for weight in coefficients.values()])
            yield first, last, target, list(coefficients), weights, paths, level


def _rule_tags(rules):
    return list(
        dict.fromkeys(tag for _, _, target, sources, _, _, _ in rules for tag in [target, *sources])
    )


def _compile_rules(rules):
    """Map tags to positions once per version, shared by all its batches."""
    tags = _rule_tags(rules)
    positions = {tag: i for i, tag in enumerate(tags)}

    def indices(names):
        return [positions[name] for name in names]

    by_sequence = {}
    for _, _, target, sources, weights, paths, level in rules:
        by_sequence.setdefault(level, []).append(
            (
                positions[target],
                indices(sources),
                weights,
                [(indices(required), indices(missing)) for required, missing in paths],
            )
        )
    return tags, [by_sequence[level] for level in sorted(by_sequence, reverse=True)]


def _apply_sequence(values, present, compiled):
    # Later rules can unlock earlier ones. Each successful pass fills at least one cell.
    while True:
        changed = False
        for target, sources, weights, paths in compiled:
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


def _compute_batch(batch: pd.DataFrame, tags, compiled) -> pd.DataFrame:
    # Each row represents one filing and one exact interval, including instants.
    wide = batch.set_index(_KEY[1:], append=True)["value"].unstack("tag")
    values = wide.reindex(columns=tags).to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    present = ~np.isnan(values)
    originally_missing = ~present

    # Finish each sequence before exposing its results to lower sequences.
    for rules in compiled:
        _apply_sequence(values, present, rules)

    rows, columns = np.nonzero(originally_missing & present)
    updates = wide.index.take(rows).to_frame(index=False)
    updates["tag"] = np.asarray(tags, dtype=object)[columns]
    updates["value"] = values[rows, columns]
    updates["is_computed"] = True
    return updates


def apply_formula_arcs(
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
            computed = _compute_batch(batch, tags, compiled)
            if not computed.empty:
                updates.append(computed)
            completed += 1
            if completed % interval == 0 or completed == total:
                logger.info(f"Formula arcs: {completed}/{total} batches complete")

    return _append_updates(output, updates)


def _append_updates(output, updates):
    if not updates:
        return output

    # Replace only null placeholders. Non-null figures never appear in updates.
    computed = pd.concat(updates, ignore_index=True)
    if output["value"].isna().any():
        filled = pd.MultiIndex.from_frame(computed[_KEY])
        output = output.loc[~pd.MultiIndex.from_frame(output[_KEY]).isin(filled)]
    if isinstance(output["tag"].dtype, pd.CategoricalDtype):
        extra = pd.Index(computed["tag"].unique()).difference(
            output["tag"].cat.categories, sort=False
        )
        output["tag"] = output["tag"].cat.add_categories(extra)
    computed = computed.astype(output.dtypes.to_dict())
    return pd.concat([output, computed[output.columns]], ignore_index=True)
