"""Learn formula applicability from filings and export production rules."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from contextvars import ContextVar
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from .compute.applicability_plan import _validate_probability

logger = get_logger()
_progress_enabled = ContextVar("applicability_progress", default=True)
_DENSE_LIMIT = 4 * 1024**3


def _log_progress(message, *args):
    if _progress_enabled.get():
        logger.info(message, *args)


def learn_formula_applicability_v2(
    formula_ranges: dict[str, int],
    df: pd.DataFrame,
    sub: pd.DataFrame,
    relevant_tags: list[str],
    *,
    formulas_df: pd.DataFrame,
    min_true: int = 10,
    min_test_accuracy: float = 0.90,
    min_precision: float = 0.95,
    min_prediction_probability: float = 0.5,
    conditional_min_test_accuracy: float | None = None,
    conditional_min_precision: float | None = None,
    false_positive_weight: float = 5.0,
    test_size: float = 0.25,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_child_samples: int = 20,
    random_state: int = 0,
    n_jobs: int = 1,
    scratch_dir: str | Path | None = None,
    special_formulas: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the filing learner with one synthetic accession per complete interval.

    special_formulas maps exact formulas to comma-separated optional tags.
    Each interval participates independently in the train/test split. Restore
    the original (adsh, start, end) labels on both returned tables.
    """
    _validate_probability(min_prediction_probability)
    keys = ["adsh", "start", "end"]
    _log_progress("Indexing reporting intervals for %d facts", len(df))
    groups = df.groupby(keys, sort=False, observed=True, dropna=True)
    codes = groups.ngroup()
    intervals = groups.size().index
    del groups
    valid = codes.notna()
    facts = df[["tag", "value"]].copy(deep=False)
    if not valid.all():
        facts = facts.loc[valid]
        codes = codes.loc[valid]
    facts.columns = ["tag", "reported_figure"]
    facts.insert(0, "adsh", codes.to_numpy(dtype=np.int64))
    del codes, valid

    metadata = sub[["adsh", "sic", "version"]].drop_duplicates()
    submissions = pd.DataFrame({
        "adsh": np.arange(len(intervals)),
        "original": intervals.get_level_values("adsh"),
    }).merge(metadata.rename(columns={"adsh": "original"}), on="original", how="inner")
    submissions = submissions.drop(columns="original")
    _log_progress("Prepared %d intervals as synthetic accessions", len(intervals))
    diagnostics, figures, computed = learn_formula_applicability(
        formula_ranges, facts, submissions, relevant_tags,
        special_formulas=special_formulas,
        formulas_df=formulas_df, min_true=min_true, min_test_accuracy=min_test_accuracy,
        min_precision=min_precision, false_positive_weight=false_positive_weight,
        min_prediction_probability=min_prediction_probability,
        conditional_min_test_accuracy=conditional_min_test_accuracy,
        conditional_min_precision=conditional_min_precision,
        test_size=test_size, rtol=rtol, atol=atol, n_estimators=n_estimators,
        learning_rate=learning_rate, max_depth=max_depth, min_child_samples=min_child_samples,
        random_state=random_state, n_jobs=n_jobs, scratch_dir=scratch_dir,
    )
    labels = intervals.take(figures.index.to_numpy(dtype=np.intp))
    figures.index = computed.index = labels
    return diagnostics, figures, computed


def learn_formula_applicability_v2_debug(
    formula_ranges: dict[str, int],
    df: pd.DataFrame,
    sub: pd.DataFrame,
    relevant_tags: list[str],
    *,
    formulas_df: pd.DataFrame,
    min_true: int = 10,
    min_test_accuracy: float = 0.90,
    min_precision: float = 0.95,
    min_prediction_probability: float = 0.5,
    conditional_min_test_accuracy: float | None = None,
    conditional_min_precision: float | None = None,
    false_positive_weight: float = 5.0,
    test_size: float = 0.25,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_child_samples: int = 20,
    random_state: int = 0,
    n_jobs: int = 1,
    scratch_dir: str | Path | None = None,
    special_formulas: dict[str, str] | None = None,
    report_tags: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run V2 quietly and optionally restrict diagnostic rows by target tag.

    All stages run before filtering, so intermediate fills remain available.
    """
    # Keep concurrent learners and the caller's logger configuration unaffected.
    token = _progress_enabled.set(False)
    try:
        diagnostics, figures, computed = learn_formula_applicability_v2(
            formula_ranges, df, sub, relevant_tags, formulas_df=formulas_df,
            min_true=min_true, min_test_accuracy=min_test_accuracy, min_precision=min_precision,
            min_prediction_probability=min_prediction_probability,
            conditional_min_test_accuracy=conditional_min_test_accuracy,
            conditional_min_precision=conditional_min_precision,
            false_positive_weight=false_positive_weight, test_size=test_size, rtol=rtol, atol=atol,
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
            min_child_samples=min_child_samples, random_state=random_state, n_jobs=n_jobs,
            scratch_dir=scratch_dir, special_formulas=special_formulas,
        )
    finally:
        _progress_enabled.reset(token)

    if report_tags is not None:
        diagnostics = diagnostics.loc[diagnostics["selected_tag"].isin(report_tags)]
    return diagnostics, figures, computed


def _matrix(shape, dtype, scratch_dir):
    if scratch_dir is None or not all(shape):
        return np.zeros(shape, dtype=dtype, order="F")
    # New files are zero initialized. The mapping outlives the file handle.
    with tempfile.TemporaryFile(dir=scratch_dir) as file:
        return np.memmap(file, dtype=dtype, mode="w+", shape=shape, order="F")


def _populate_values(
    df, eligible, keys, value_col, index, columns, formula_tags, *,
    batch_size=500_000, scratch_dir=None,
):
    """Scatter facts into one float64 matrix with bounded temporary storage."""
    values = _matrix((len(index), len(columns)), np.float64, scratch_dir)
    values.fill(np.nan)
    conflict = f"df has conflicting figures for the same ({', '.join(keys)}, formula tag)."
    for start in range(0, len(df), batch_size):
        block = slice(start, start + batch_size)
        batch = df.iloc[block]
        keep = eligible.iloc[block] & batch["tag"].isin(columns) & batch[value_col].notna()
        facts = batch.loc[keep, [*keys, "tag", value_col]].drop_duplicates()
        if facts.empty:
            continue

        duplicates = facts.duplicated([*keys, "tag"])
        if facts.loc[duplicates, "tag"].isin(formula_tags).any():
            raise ValueError(conflict)
        facts = facts.loc[~duplicates]
        labels = pd.MultiIndex.from_frame(facts[keys]) if len(keys) > 1 else facts[keys[0]]
        rows = index.get_indexer(labels)
        cols = columns.get_indexer(facts["tag"])
        incoming = facts[value_col].to_numpy(dtype=np.float64)

        # Across batches, preserve the first feature-only value and reject
        # conflicting formula values just as for duplicates within a batch.
        previous = values[rows, cols]
        empty = np.isnan(previous)
        if facts.loc[~empty & (previous != incoming), "tag"].isin(formula_tags).any():
            raise ValueError(conflict)
        values[rows[empty], cols[empty]] = incoming[empty]
    return values


def _retained_ranges(rules, wanted_tags):
    """Trace dependencies backwards through rules sorted in execution order."""
    # The set of active rules is constant between successive boundaries.
    boundaries = sorted(
        {rule["version_from"] for rule in rules}
        | {rule["version_to"] + 1 for rule in rules}
    )
    retained_ranges = [[] for _ in rules]

    for start, next_start in zip(boundaries, boundaries[1:]):
        needed = wanted_tags.copy()
        inputs_from_stage = set()
        current_stage = None

        for rule_index in range(len(rules) - 1, -1, -1):
            rule = rules[rule_index]
            if not rule["version_from"] <= start <= rule["version_to"]:
                continue

            stage = "conditional" if rule.get("conditional") else rule["stage_key"]
            if stage != current_stage:
                # Rules in a stage read the values available before that stage.
                needed.update(inputs_from_stage)
                inputs_from_stage.clear()
                current_stage = stage

            if rule["selected_tag"] not in needed:
                continue

            inputs_from_stage.update(rule["dependencies"])
            ranges = retained_ranges[rule_index]
            if ranges and ranges[-1][1] + 1 == start:
                ranges[-1] = (ranges[-1][0], next_start - 1)
            else:
                ranges.append((start, next_start - 1))

    return retained_ranges


def learn_formula_applicability(
    formula_ranges: dict[str, int],
    df: pd.DataFrame,
    sub: pd.DataFrame,
    relevant_tags: list[str],
    *,
    formulas_df: pd.DataFrame,
    min_true: int = 10,
    min_test_accuracy: float = 0.90,
    min_precision: float = 0.95,
    min_prediction_probability: float = 0.5,
    conditional_min_test_accuracy: float | None = None,
    conditional_min_precision: float | None = None,
    false_positive_weight: float = 5.0,
    test_size: float = 0.25,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_child_samples: int = 20,
    random_state: int = 0,
    n_jobs: int = 1,
    scratch_dir: str | Path | None = None,
    special_formulas: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return applicability diagnostics, filled figures, and a computed mask.

    Special formulas require all non-optional sources and bypass model fitting.
    Pass the tag-depth mapping as formula_ranges and the versioned formula
    DataFrame as formulas_df. Both are returned by build_statement_formulas().
    Conditional thresholds default to their standard counterparts. Rules that
    only meet conditional thresholds are exported without filling training data.
    Only check arcs and version ranges that can supply relevant_tags directly
    or through later stages. Disjoint retained ranges are trained separately.
    Large, sparsely populated results use pandas sparse columns. Otherwise
    scratch_dir optionally backs the dense output with temporary files.
    """
    from lightgbm import LGBMClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import train_test_split

    min_prediction_probability = _validate_probability(min_prediction_probability)
    tag_depths = formula_ranges
    feature_tags = tuple(dict.fromkeys(relevant_tags))
    feature_names = [f"feature_{i}" for i in range(len(feature_tags))]

    if not feature_tags:
        raise ValueError("relevant_tags must contain at least one tag.")
    if any(
        not isinstance(depth, Integral) or depth < 1
        for depth in tag_depths.values()
    ):
        raise ValueError("Tag depths must be positive integers.")
    if min_true < 1:
        raise ValueError("min_true must be at least 1.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 <= min_test_accuracy <= 1 or not 0 <= min_precision <= 1:
        raise ValueError("Accuracy and precision thresholds must be between 0 and 1.")
    if conditional_min_test_accuracy is None:
        conditional_min_test_accuracy = min_test_accuracy
    if conditional_min_precision is None:
        conditional_min_precision = min_precision
    if not 0 <= conditional_min_test_accuracy <= 1 or not 0 <= conditional_min_precision <= 1:
        raise ValueError("Conditional accuracy and precision thresholds must be between 0 and 1.")
    if not np.isfinite(false_positive_weight) or false_positive_weight <= 0:
        raise ValueError("false_positive_weight must be finite and positive.")

    term_pattern = re.compile(r"([+-])(?:(\d+)\*)?([^+\-*\s]+)")
    range_columns = ["version_from", "version_to", "formula"]
    has_selected_tag = "selected_tag" in formulas_df
    rule_columns = range_columns + (["selected_tag"] if has_selected_tag else [])

    optional_by_formula = {}
    for formula, tags in (special_formulas or {}).items():
        if not isinstance(tags, str) or any(c.isspace() for c in tags):
            raise ValueError("Optional tags must be comma-separated without whitespace.")
        optional = set(tags.split(",")) if tags else set()
        if "" in optional:
            raise ValueError("Empty optional tag name.")
        optional_by_formula[formula] = optional

    candidates_by_stage = defaultdict(list)

    for row in formulas_df[rule_columns].drop_duplicates().itertuples(
        index=False, name=None
    ):
        start, end, formula = row[:3]
        if pd.isna(start) or pd.isna(end) or start > end:
            raise ValueError(f"Invalid version interval for {formula!r}.")
        if not isinstance(formula, str):
            raise ValueError(f"Invalid formula: {formula!r}")

        expression = formula if formula.startswith(("+", "-")) else "+" + formula
        terms = list(term_pattern.finditer(expression))
        if not terms or "".join(term.group() for term in terms) != expression:
            raise ValueError(f"Invalid formula: {formula!r}")

        coefficients = Counter()
        for term in terms:
            sign, magnitude, tag = term.groups()
            coefficients[tag] += int(magnitude or 1) * (1 if sign == "+" else -1)

        coefficients = {tag: weight for tag, weight in coefficients.items() if weight}
        unknown_depths = coefficients.keys() - tag_depths.keys()
        if unknown_depths:
            raise ValueError(f"Missing depth for {formula!r}: {sorted(unknown_depths)}")

        optional = optional_by_formula.get(formula, set())
        if optional - coefficients.keys():
            raise ValueError(f"Unknown optional tags for {formula!r}: {sorted(optional - coefficients.keys())}")
        targets = [row[3]] if has_selected_tag else list(coefficients)
        for target in targets:
            if target not in coefficients:
                raise ValueError(f"Target {target!r} is absent from {formula!r}.")

            if target in optional:
                continue
            sources = [tag for tag in coefficients if tag != target]
            if not sources:
                continue

            depth = tag_depths[target]
            highest_source_depth = min(tag_depths[tag] for tag in sources)
            if highest_source_depth < depth:
                direction = "downwards"
            elif highest_source_depth == depth:
                direction = "same-level"
            else:
                direction = "upwards"

            weights = np.array(
                [-coefficients[tag] / coefficients[target] for tag in sources],
                dtype=np.float64,
            )
            candidates_by_stage[depth, direction].append({
                "version_from": start,
                "version_to": end,
                "selected_tag": target,
                "dependencies": sources,
                "formula": formula,
                "weights": weights,
            })

    def predict_applicable(classifier, features):
        if isinstance(classifier, DummyClassifier):
            return np.ones(len(features), dtype=bool)
        return classifier.predict_proba(features)[:, 1] > min_prediction_probability

    max_tag_depth = max(tag_depths.values(), default=0)
    stages = [
        ("up", depth, direction)
        for depth in range(max_tag_depth, 0, -1)
        for direction in ("upwards", "same-level")
    ] + [
        ("down", depth, direction)
        for depth in range(1, max_tag_depth + 1)
        for direction in ("downwards", "same-level")
    ]

    # Same-level rules run twice. Their usefulness can differ between passes.
    # All potential missingness features are already requested output tags.
    candidates = [
        dict(rule, stage_key=stage)
        for stage in stages
        for rule in candidates_by_stage[stage[1:]]
    ]
    del candidates_by_stage
    retained = _retained_ranges(candidates, set(feature_tags))
    rules_by_stage = defaultdict(list)
    formula_tags = set()
    for rule, ranges in zip(candidates, retained):
        for start, end in ranges:
            target = rule["selected_tag"]
            sources = rule["dependencies"]
            rules_by_stage[rule["stage_key"]].append(
                (start, end, rule["formula"], target, sources, rule["weights"])
            )
            formula_tags.add(target)
            formula_tags.update(sources)
    del candidates, retained

    # Align both taxonomy version and SIC to the fact rows by accession number.
    filings = sub[["adsh", "version", "sic"]].dropna(
        subset=["adsh", "version"]
    ).copy()
    filings["sic"] = pd.to_numeric(filings["sic"], errors="raise")
    filings = filings.drop_duplicates()
    if filings["adsh"].duplicated().any():
        raise ValueError("sub has conflicting version or SIC values for an adsh.")
    filings = filings.set_index("adsh")

    needed_tags = sorted(formula_tags.union(feature_tags))
    index = filings.index
    columns = pd.Index(needed_tags, name="tag")
    required = len(index) * len(columns) * 9
    sparse = required > _DENSE_LIMIT and len(df) < len(index) * len(columns) // 4
    if sparse:
        _log_progress("Using sparse columns to avoid %.2f GB of dense storage", required / 1e9)
        values, computed = _sparse_columns(df, index, columns, formula_tags)
    else:
        if scratch_dir is not None and shutil.disk_usage(scratch_dir).free < required:
            raise OSError(f"Need {required / 1e9:.2f} GB free in {scratch_dir} for figures and mask.")
        values = _populate_values(
            df, df["adsh"].isin(index), ["adsh"], "reported_figure",
            index, columns, formula_tags, scratch_dir=scratch_dir,
        )
        computed = _matrix(values.shape, np.bool_, scratch_dir)

    needs_training = not optional_by_formula or any(
        formula not in optional_by_formula
        for rules in rules_by_stage.values()
        for _, _, formula, *_ in rules
    )
    if needs_training and len(filings) < 2:
        raise ValueError("At least two filings are required for a train/test split.")

    is_train = np.zeros(len(filings), dtype=bool)
    if needs_training:
        train_rows, _ = train_test_split(
            np.arange(len(filings)),
            test_size=min(int(np.ceil(test_size * len(filings))), len(filings) - 1),
            random_state=random_state,
        )
        is_train[train_rows] = True
    versions = filings["version"].to_numpy()
    sic_values = filings["sic"].to_numpy(dtype=np.float64, na_value=np.nan)

    tag_index = {tag: position for position, tag in enumerate(needed_tags)}
    feature_columns = [tag_index[tag] for tag in feature_tags]
    feature_position = {tag: position for position, tag in enumerate(feature_tags)}

    def make_features(rows, target, arc_values):
        # A constant classifier ignores its inputs. Preserve the feature names
        # and shape without materializing a potentially huge training matrix.
        if sparse and isinstance(model, DummyClassifier):
            names = [*feature_names, "arc_value", "arc_near_zero", "sic"]
            return pd.DataFrame(np.broadcast_to(False, (len(rows), len(names))),
                                columns=names, copy=False)
        # Gather one column at a time instead of copying a float64 feature matrix.
        missing = np.empty((len(rows), len(feature_columns)), dtype=bool, order="F")
        for position, column in enumerate(feature_columns):
            np.isnan(values[rows, column], out=missing[:, position])
        if target in feature_position:
            # Assess applicability under the same target-present assumption
            # used to construct the training labels.
            missing[:, feature_position[target]] = False

        features = pd.DataFrame(missing, columns=feature_names)
        features["arc_value"] = arc_values
        features["arc_near_zero"] = np.abs(arc_values) < 1.0
        features["sic"] = sic_values[rows]
        return features

    diagnostic_columns = [
        "pass", "direction", "depth", *range_columns, "selected_tag",
        "model", "feature_tags", "uses_sic", "n_train", "n_true", "n_test",
        "n_test_true", "n_test_false", "n_test_false_positive",
        "n_test_false_negative", "test_accuracy", "precision",
        "false_positive_rate", "false_negative_rate", "accepted",
        "conditionally_accepted", "status", "n_filled", "min_prediction_probability",
    ]
    if optional_by_formula:
        diagnostic_columns.append("mandatory_sources")
    diagnostics = []
    total_checks = sum(map(len, rules_by_stage.values()))

    processed = 0

    def track_progress(rules):
        nonlocal processed
        for rule in rules:
            yield rule
            # Count completed checks even when a rule was rejected early.
            processed += 1
            if processed % 100 == 0:
                _log_progress("Processed %d of %d arcs", processed, total_checks)

    for pass_name, depth, direction in stages:
        pending = []
        rules = rules_by_stage[pass_name, depth, direction]
        for start, end, formula, target, sources, weights in track_progress(rules):
            target_column = tag_index[target]
            source_columns = [tag_index[tag] for tag in sources]
            optional = optional_by_formula.get(formula)
            mandatory = None if optional is None else tuple(tag for tag in sources if tag not in optional)
            if sparse:
                rows = np.unique(np.concatenate([values.data[c].index.values for c in source_columns]))
                in_range = rows[(versions[rows] >= start) & (versions[rows] <= end)]
                source_values = np.column_stack([values[in_range, c] for c in source_columns])
            else:
                in_range = np.flatnonzero((versions >= start) & (versions <= end))
                source_values = values[np.ix_(in_range, source_columns)]
            source_missing = np.isnan(source_values)
            candidate = np.where(source_missing, 0.0, source_values) @ weights
            usable = (~source_missing).any(axis=1) & np.isfinite(candidate)

            if mandatory is not None:
                required = [i for i, tag in enumerate(sources) if tag in mandatory]
                usable &= ~source_missing[:, required].any(axis=1)

            # Only original target figures supply ground-truth labels.
            present = ~np.isnan(values[in_range, target_column])
            evaluated = usable & present & ~computed[in_range, target_column]
            labeled_rows = in_range[evaluated]
            actual = values[labeled_rows, target_column]
            estimated = candidate[evaluated]
            scale = np.maximum(np.abs(actual), np.abs(estimated))
            holds = np.abs(actual - estimated) <= atol + rtol * scale

            train = is_train[labeled_rows]
            y_train = holds[train]
            y_test = holds[~train]
            n_true = int(y_train.sum())
            n_test_true = int(y_test.sum())
            n_test_false = len(y_test) - n_test_true

            diagnostic = {
                "pass": pass_name,
                "direction": direction,
                "depth": depth,
                "version_from": start,
                "version_to": end,
                "formula": formula,
                "selected_tag": target,
                "model": None,
                "feature_tags": feature_tags,
                "uses_sic": False,
                "n_train": len(y_train),
                "n_true": n_true,
                "n_test": len(y_test),
                "n_test_true": n_test_true,
                "n_test_false": n_test_false,
                "accepted": False,
                "conditionally_accepted": False,
                "n_filled": 0,
                "min_prediction_probability": min_prediction_probability,
            }
            diagnostics.append(diagnostic)

            if mandatory is not None:
                diagnostic.update(accepted=True, status="mandatory_tags", mandatory_sources=mandatory)
                fillable = usable & ~present
                pending.append((target_column, in_range[fillable], candidate[fillable], diagnostic))
                continue

            if n_true < min_true:
                diagnostic["status"] = "insufficient_training_positives"
                continue
            if not len(y_test):
                diagnostic["status"] = "no_test_filings"
                continue

            if y_train.all():
                model = DummyClassifier(strategy="constant", constant=True)
            else:
                model = LGBMClassifier(
                    objective="binary",
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    num_leaves=min(31, 2**max_depth) if max_depth > 0 else 31,
                    min_child_samples=min_child_samples,
                    class_weight={False: false_positive_weight, True: 1.0},
                    random_state=random_state,
                    n_jobs=n_jobs,
                    verbosity=-1,
                )

            X_train = make_features(labeled_rows[train], target, estimated[train])
            X_test = make_features(labeled_rows[~train], target, estimated[~train])
            model.fit(X_train, y_train)
            del X_train
            predicted = predict_applicable(model, X_test)
            del X_test

            tp = int(np.count_nonzero(predicted & y_test))
            fp = int(np.count_nonzero(predicted & ~y_test))
            fn = n_test_true - tp
            accuracy = float(np.mean(predicted == y_test))
            precision = tp / (tp + fp) if tp + fp else np.nan
            accepted = bool(
                accuracy >= min_test_accuracy
                and np.isfinite(precision)
                and precision >= min_precision
            )

            conditional = bool(
                not accepted
                and accuracy >= conditional_min_test_accuracy
                and np.isfinite(precision)
                and precision >= conditional_min_precision
            )
            diagnostic.update(
                model=model,
                uses_sic=isinstance(model, LGBMClassifier),
                n_test_false_positive=fp,
                n_test_false_negative=fn,
                test_accuracy=accuracy,
                precision=precision,
                false_positive_rate=fp / n_test_false if n_test_false else np.nan,
                false_negative_rate=fn / n_test_true if n_test_true else np.nan,
                accepted=accepted,
                conditionally_accepted=conditional,
                status=("accepted" if accepted else
                        "conditionally_accepted" if conditional else "below_threshold"),
            )

            if not accepted:
                continue

            fillable = usable & ~present
            fill_rows = in_range[fillable]
            if fill_rows.size:
                fill_values = candidate[fillable]
                applicable = predict_applicable(
                    model, make_features(fill_rows, target, fill_values)
                )
                pending.append((
                    target_column,
                    fill_rows[applicable],
                    fill_values[applicable],
                    diagnostic,
                ))

        # Every model in this stage reads the same figures. The first
        # accepted rule proposing a value for a cell wins.
        for target_column, rows, estimates, diagnostic in pending:
            still_missing = np.isnan(values[rows, target_column])
            filled_rows = rows[still_missing]
            values[filled_rows, target_column] = estimates[still_missing]
            computed[filled_rows, target_column] = True
            diagnostic["n_filled"] = int(still_missing.sum())

    applicability = pd.DataFrame.from_records(
        diagnostics, columns=diagnostic_columns
    )
    if sparse:
        return applicability, values.frame(index, columns), computed.frame(index, columns)
    filled_figures = pd.DataFrame(values, index=index, columns=columns, copy=False)
    computed_mask = pd.DataFrame(computed, index=index, columns=columns, copy=False)
    return applicability, filled_figures, computed_mask


def save_applicability_json(
    applicability: pd.DataFrame,
    relevant_tags: list[str],
    filename: str | Path,
) -> int:
    """Export standard and conditional rules and return their combined entry count."""
    from sklearn.dummy import DummyClassifier

    columns = [
        "pass",
        "direction",
        "depth",
        "version_from",
        "version_to",
        "formula",
        "selected_tag",
        "model",
        "feature_tags",
    ]
    accepted = applicability["accepted"].fillna(False).astype(bool)
    conditional = applicability.get(
        "conditionally_accepted", pd.Series(False, index=applicability.index)
    ).fillna(False).astype(bool) & ~accepted
    selected = applicability.loc[accepted | conditional, columns].copy()
    if "mandatory_sources" in applicability:
        mandatory = applicability.loc[accepted | conditional, "mandatory_sources"]
        selected["mandatory_sources"] = mandatory.where(mandatory.notna(), None)
    else:
        selected["mandatory_sources"] = None
    selected["conditional"] = conditional.loc[accepted | conditional]

    term_pattern = re.compile(r"([+-])(?:(\d+)\*)?([^+\-*\s]+)")
    stage_offsets = {
        ("up", "upwards"): 0,
        ("up", "same-level"): 1,
        ("down", "downwards"): 0,
        ("down", "same-level"): 1,
    }
    wanted_tags = set(relevant_tags)
    rules = []

    for row_order, row in enumerate(selected.itertuples(index=False, name=None)):
        (
            pass_name, direction, depth, version_from, version_to,
            formula, target, model, feature_tags, mandatory, is_conditional,
        ) = row

        stage_key = (
            0 if pass_name == "up" else 1,
            -int(depth) if pass_name == "up" else int(depth),
            stage_offsets[pass_name, direction],
        )

        expression = formula if formula.startswith(("+", "-")) else "+" + formula
        terms = list(term_pattern.finditer(expression))
        if not terms or "".join(term.group() for term in terms) != expression:
            raise ValueError(f"Invalid formula: {formula!r}")

        coefficients = Counter()
        for term in terms:
            sign, magnitude, tag = term.groups()
            coefficients[tag] += int(magnitude or 1) * (1 if sign == "+" else -1)

        if not coefficients[target]:
            raise ValueError(f"Target {target!r} is absent from {formula!r}.")

        dependencies = {
            tag for tag, coefficient in coefficients.items()
            if coefficient and tag != target
        }

        is_dummy = isinstance(model, DummyClassifier)
        uses_arc_value = False
        uses_arc_near_zero = False
        uses_sic = False
        if mandatory is not None:
            feature_tags = ()
        elif is_dummy:
            if model.classes_.tolist() != [True]:
                raise ValueError("Expected the pipeline's constant-True dummy model.")
            feature_tags = ()
        else:
            feature_tags = tuple(feature_tags)
            booster = model.booster_
            feature_names = booster.feature_name()
            uses_sic = bool(feature_names and feature_names[-1] == "sic")
            if len(feature_names) < len(feature_tags) + int(uses_sic):
                raise ValueError(f"Feature count does not match model for {target!r}.")
            arc_features = feature_names[len(feature_tags):]
            if uses_sic:
                arc_features = arc_features[:-1]
            uses_arc_value = "arc_value" in arc_features
            uses_arc_near_zero = "arc_near_zero" in arc_features
            if arc_features not in ([], ["arc_value"], ["arc_value", "arc_near_zero"]):
                raise ValueError(f"Unexpected feature layout for {target!r}.")

            split_counts = booster.feature_importance(importance_type="split")
            # Only tag-missingness columns can depend on earlier arcs.
            tag_split_counts = split_counts[:len(feature_tags)]
            dependencies.update(
                tag for tag, count in zip(feature_tags, tag_split_counts)
                if count > 0 and tag != target
            )

        rules.append({
            "stage_key": stage_key,
            "row_order": row_order,
            "conditional": is_conditional,
            "version_from": int(version_from),
            "version_to": int(version_to),
            "formula": formula,
            "selected_tag": target,
            "model": model,
            "is_dummy": is_dummy,
            "mandatory_sources": mandatory,
            "feature_tags": feature_tags,
            "uses_arc_value": uses_arc_value,
            "uses_arc_near_zero": uses_arc_near_zero,
            "uses_sic": uses_sic,
            "dependencies": dependencies,
        })

    rules.sort(key=lambda rule: (rule["stage_key"], rule["row_order"]))
    stage_numbers = {
        key: number
        for number, key in enumerate(
            sorted({rule["stage_key"] for rule in rules}), start=1
        )
    }

    # Conditional outputs are terminal. Only requested targets can be useful,
    # and their inputs may come from any completed standard stage.
    rules = [r for r in rules if not r["conditional"]] + [
        r for r in rules if r["conditional"] and r["selected_tag"] in wanted_tags
    ]
    retained_ranges = _retained_ranges(rules, wanted_tags)

    entries = []
    conditional_entries = []
    shared_layout = None

    for order, (rule, ranges) in enumerate(zip(rules, retained_ranges), start=1):
        if not ranges:
            continue

        model_text = None
        if not rule["is_dummy"] and rule["mandatory_sources"] is None:
            layout = (
                rule["feature_tags"], rule["uses_arc_value"],
                rule["uses_arc_near_zero"], rule["uses_sic"],
            )
            if shared_layout is None:
                shared_layout = layout
            elif layout != shared_layout:
                raise ValueError(
                    "Exported LightGBM models have different feature layouts."
                )

            model_text = rule["model"].booster_.model_to_string()

        for version_from, version_to in ranges:
            branch = conditional_entries if rule["conditional"] else entries
            branch.append({
                "stage": stage_numbers[rule["stage_key"]],
                "order": order,
                "version_from": version_from,
                "version_to": version_to,
                "formula": rule["formula"],
                "selected_tag": rule["selected_tag"],
                "model_text": model_text,
                "is_dummy": rule["is_dummy"],
                **({"mandatory_sources": rule["mandatory_sources"]}
                   if rule["mandatory_sources"] is not None else {}),
            })

    feature_tags, uses_arc_value, uses_arc_near_zero, uses_sic = shared_layout or (
        (), False, False, False
    )
    threshold = 0.5
    if "min_prediction_probability" in applicability and not applicability.empty:
        thresholds = applicability["min_prediction_probability"].unique()
        if len(thresholds) != 1:
            raise ValueError("Cannot export rules with different prediction thresholds.")
        threshold = _validate_probability(thresholds[0])
    payload = {
        "min_prediction_probability": threshold,
        "feature_tags": list(feature_tags),
        "uses_arc_value": uses_arc_value,
        "uses_arc_near_zero": uses_arc_near_zero,
        "uses_sic": uses_sic,
        "rules": entries,
        "conditional_rules": conditional_entries,
    }

    with Path(filename).open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")

    return len(entries) + len(conditional_entries)


class _SparseColumns:
    """Store only present rows per tag, keyed by positional accession ID."""

    def __init__(self, columns, fill):
        self.fill = fill
        self.data = [
            pd.Series(index=pd.Index([], dtype="int64"), dtype=type(fill))
            for _ in columns
        ]

    def __getitem__(self, key):
        rows, col = key
        return self.data[col].reindex(rows, fill_value=self.fill).to_numpy()

    def __setitem__(self, key, values):
        rows, col = key
        if rows.size:
            # The stage commit checks that these cells are still missing.
            self.data[col] = pd.concat([self.data[col], pd.Series(values, index=rows)])

    def frame(self, index, columns):
        # Convert one column at a time so even the returned tables stay sparse.
        result = {}
        for tag, series in zip(columns, self.data):
            dense = np.full(len(index), self.fill)
            dense[series.index] = series.to_numpy()
            result[tag] = pd.arrays.SparseArray(dense, fill_value=self.fill)
        # Passing columns to this constructor can temporarily densify every array.
        frame = pd.DataFrame(result, index=index, copy=False)
        frame.columns = columns
        return frame


def _sparse_columns(df, index, columns, formula_tags):
    values = _SparseColumns(columns, np.nan)
    computed = _SparseColumns(columns, False)
    groups = df.groupby("tag", observed=True, sort=False).indices
    for col, tag in enumerate(columns):
        if tag not in groups:
            continue
        positions = groups[tag]
        rows = index.get_indexer(df["adsh"].iloc[positions])
        amounts = df["reported_figure"].iloc[positions].to_numpy(dtype=float, na_value=np.nan)
        keep = (rows >= 0) & ~np.isnan(amounts)
        series = pd.Series(amounts[keep], index=rows[keep])
        if series.index.duplicated().any():
            first = series[~series.index.duplicated()]
            if tag in formula_tags and not np.array_equal(
                series.to_numpy(), first.reindex(series.index).to_numpy()
            ):
                raise ValueError("df has conflicting figures for the same (adsh, formula tag).")
            series = first
        values.data[col] = series
    return values, computed
