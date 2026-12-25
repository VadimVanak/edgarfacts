import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd
from lightgbm import Booster

from edgarfacts import learn_formula_applicability, load_applicability_json, save_applicability_json


class TestApplicability(TestCase):
    def learn(self, mixed=False, rule_count=1, **kwargs):
        sub = pd.DataFrame({
            "adsh": range(102),
            "version": [2022] * 101 + [2023],
            "sic": [1000, 2000] * 51,
        })
        facts = pd.DataFrame(
            [(i, "Source", 5) for i in range(102)]
            + [(i, "Total", 11 if mixed and i % 2 else 10) for i in range(100)],
            columns=["adsh", "tag", "reported_figure"],
        )
        formulas = pd.DataFrame(
            [(2022, 2022 + i, "Total-2*Source", "Total") for i in range(rule_count)],
            columns=["version_from", "version_to", "formula", "selected_tag"],
        )
        return learn_formula_applicability(
            {"Total": 1, "Source": 2}, facts, sub, ["Total", "Source"],
            formulas_df=formulas, **kwargs
        )

    def export(self, diagnostics, count):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            self.assertEqual(save_applicability_json(diagnostics, ["Total"], path), count)
            return json.loads(path.read_text(encoding="utf-8"))

    def test_threshold_controls_validation_and_filling(self):
        import numpy as np
        from unittest.mock import patch

        def scores(features):
            positive = np.where(features["sic"] == 1000, 0.9, 0.8)
            if len(features) == 1:
                positive[:] = 0.8
            return np.column_stack((1 - positive, positive))

        with patch("lightgbm.LGBMClassifier.predict_proba", side_effect=scores):
            diagnostics, _, mask = self.learn(mixed=True, min_prediction_probability=0.8)
            self.assertTrue(diagnostics.loc[0, "accepted"])
            self.assertEqual(diagnostics.loc[0, "precision"], 1.0)
            self.assertFalse(mask.to_numpy().any())
            rejected, _, _ = self.learn(mixed=True, min_prediction_probability=0.9)
            self.assertFalse(rejected.loc[0, "accepted"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            save_applicability_json(diagnostics, ["Total"], path)
            self.assertEqual(load_applicability_json(path).min_prediction_probability, 0.8)

    def test_invalid_probability(self):
        for threshold in (-0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(
                ValueError, "min_prediction_probability"
            ):
                self.learn(min_prediction_probability=threshold)

    def test_conditional_rules_export_without_training_fills(self):
        import numpy as np
        from unittest.mock import patch
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        def all_positive(features):
            return np.tile([0.1, 0.9], (len(features), 1))

        with patch("lightgbm.LGBMClassifier.predict_proba", side_effect=all_positive):
            rejected, _, _ = self.learn(mixed=True, min_child_samples=2)
            diagnostics, _, mask = self.learn(
                mixed=True, min_child_samples=2,
                conditional_min_test_accuracy=0.1, conditional_min_precision=0.1,
            )
        self.assertEqual(rejected.loc[0, "status"], "below_threshold")
        self.assertFalse(diagnostics.loc[0, "accepted"])
        self.assertTrue(diagnostics.loc[0, "conditionally_accepted"])
        self.assertEqual(diagnostics.loc[0, "status"], "conditionally_accepted")
        self.assertFalse(mask.to_numpy().any())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            self.assertEqual(save_applicability_json(diagnostics, ["Total"], path), 1)
            data = json.loads(path.read_text())
            self.assertEqual(data["rules"], [])
            self.assertEqual(len(data["conditional_rules"]), 1)
            plan = load_applicability_json(path)
        facts = pd.DataFrame(dict(adsh=[1], tag="Source", start=1, end=2,
                                  value=5., is_computed=False))
        sub = pd.DataFrame(dict(adsh=[1], version=2022, sic=1000))
        result = apply_applicability_plan(facts, sub, plan)
        self.assertEqual(result.set_index("tag").loc["Total", "is_computed"], 2)

    def test_invalid_conditional_thresholds(self):
        for name in ("conditional_min_test_accuracy", "conditional_min_precision"):
            with self.assertRaisesRegex(ValueError, "Conditional"):
                self.learn(**{name: 1.1})

    def test_constant_rule_fills_only_missing_in_range(self):
        diagnostics, figures, mask = self.learn()
        self.assertEqual(diagnostics.loc[0, "n_filled"], 1)
        self.assertEqual(figures.loc[100, "Total"], 10)
        self.assertTrue(pd.isna(figures.loc[101, "Total"]))
        self.assertTrue(mask.loc[100, "Total"])
        self.assertEqual(mask.to_numpy().sum(), 1)
        rule = self.export(diagnostics, 1)["rules"][0]
        self.assertTrue(rule["is_dummy"])
        self.assertIsNone(rule["model_text"])

    def test_sic_classifier_export(self):
        diagnostics, figures, mask = self.learn(mixed=True, min_child_samples=2)
        self.assertEqual(figures.loc[1, "Total"], 11)
        self.assertTrue(mask.loc[100, "Total"])
        payload = self.export(diagnostics, 1)
        self.assertTrue(payload["uses_sic"])
        self.assertTrue(payload["uses_arc_near_zero"])
        self.assertEqual(payload["feature_tags"], ["Total", "Source"])
        model = Booster(model_str=payload["rules"][0]["model_text"])
        self.assertEqual(model.feature_name(), ["feature_0", "feature_1", "arc_value", "arc_near_zero", "sic"])

    def test_rejected_rule_is_excluded(self):
        diagnostics, _, mask = self.learn(min_true=101)
        self.assertFalse(mask.to_numpy().any())
        self.assertEqual(self.export(diagnostics, 0)["rules"], [])

    def test_progress_every_100_arcs_including_rejections(self):
        with self.assertLogs("edgarfacts", level="INFO") as logs:
            diagnostics, _, _ = self.learn(rule_count=201, min_true=101)
        self.assertEqual(len(diagnostics), 201)
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            ["Processed 100 of 201 arcs", "Processed 200 of 201 arcs"],
        )

    def test_exported_classifier_round_trip(self):
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        diagnostics, _, _ = self.learn(mixed=True, min_child_samples=2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            save_applicability_json(diagnostics, ["Total"], path)
            plan = load_applicability_json(path)
        facts = pd.DataFrame(dict(adsh=[1, 2, 3], start=1, end=1, tag="Source",
                                  value=5.0, is_computed=False))
        sub = pd.DataFrame(dict(adsh=[3, 2, 1], version=[2023, 2022, 2022],
                                sic=[1000, 2000, 1000]))
        result = apply_applicability_plan(facts, sub, plan)
        filled = result[result.is_computed.eq(1)]
        self.assertEqual(filled.adsh.tolist(), [1])
        self.assertEqual(filled.value.tolist(), [10.0])

    def test_arc_value_alone_predicts_applicability_before_and_after_export(self):
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        sub = pd.DataFrame(dict(adsh=range(102), version=2022, sic=1000))
        facts = pd.DataFrame(
            [(i, "Source", 5 if i % 2 == 0 else 8) for i in range(102)]
            + [(i, "Total", 10) for i in range(100)],
            columns=["adsh", "tag", "reported_figure"],
        )
        formulas = pd.DataFrame([dict(version_from=2022, version_to=2022,
                                      formula="Total-2*Source", selected_tag="Total")])
        diagnostics, figures, mask = learn_formula_applicability(
            {"Total": 1, "Source": 2}, facts, sub, ["Total", "Source"],
            formulas_df=formulas, min_child_samples=2,
        )
        self.assertEqual(mask.index[mask["Total"]].tolist(), [100])
        self.assertEqual(figures.loc[100, "Total"], 10)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            save_applicability_json(diagnostics, ["Total"], path)
            plan = load_applicability_json(path)
        self.assertTrue(plan.uses_arc_value)
        rows = facts.rename(columns={"reported_figure": "value"}).assign(
            start=1, end=1, is_computed=False
        )
        result = apply_applicability_plan(rows, sub, plan)
        filled = result[result.is_computed.eq(1)]
        self.assertEqual(filled.adsh.tolist(), [100])
        self.assertEqual(filled.value.tolist(), [10])

    def test_near_zero_split_survives_export(self):
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        # A single split on the signed value cannot isolate the middle three cases.
        candidates = [-1.0, -0.75, 0.0, 0.75, 1.0]
        sub = pd.DataFrame(dict(adsh=range(205), version=2022, sic=1000))
        facts = pd.DataFrame(
            [(i, "Source", value / 2) for i, value in enumerate(candidates * 41)]
            + [(i, "Total", value if abs(value) < 1 else 9)
               for i, value in enumerate(candidates * 40)],
            columns=["adsh", "tag", "reported_figure"],
        )
        formulas = pd.DataFrame([dict(version_from=2022, version_to=2022,
                                      formula="Total-2*Source", selected_tag="Total")])
        diagnostics, _, mask = learn_formula_applicability(
            {"Total": 1, "Source": 2}, facts, sub, ["Total", "Source"],
            formulas_df=formulas, max_depth=1, n_estimators=1, learning_rate=1.0,
            false_positive_weight=1.0,
        )
        self.assertEqual(mask.index[mask["Total"]].tolist(), [201, 202, 203])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            save_applicability_json(diagnostics, ["Total"], path)
            plan = load_applicability_json(path)
        self.assertTrue(plan.uses_arc_near_zero)
        rows = facts.rename(columns={"reported_figure": "value"}).assign(
            start=1, end=1, is_computed=False
        )
        result = apply_applicability_plan(rows, sub, plan)
        filled = result[result.is_computed.eq(1)]
        self.assertEqual(filled.adsh.tolist(), [201, 202, 203])
        self.assertEqual(filled.value.tolist(), [-0.75, 0.0, 0.75])


class TestIntervalApplicability(TestCase):
    def learn(self, rows, extra_tags=(), **kwargs):
        from edgarfacts import learn_formula_applicability_v2

        sub = pd.DataFrame(dict(adsh=range(20), version=2023, sic=1000))
        facts = pd.DataFrame(rows, columns=["adsh", "tag", "start", "end", "value"])
        formulas = pd.DataFrame([dict(version_from=2023, version_to=2023,
                                      formula="Total-A-B", selected_tag="Total")])
        return learn_formula_applicability_v2(
            {"Total": 1, "A": 2, "B": 2}, facts, sub, ["Total", "A", "B", *extra_tags],
            formulas_df=formulas, **kwargs,
        )

    def test_exact_intervals_for_labels_and_fills(self):
        rows = []
        for filing in range(20):
            rows.extend([
                (filing, "A", 1, 3, 5),
                (filing, "Total", 1, 3, 5),
                (filing, "B", 3, 3, 9),
                (filing, "Total", 3, 3, 9),
            ])
        rows.extend([(0, "A", 1, 6, 2), (0, "B", 1, 6, 4),
                     (0, "B", 4, 6, 7), (0, "A", 4, 9, 8),
                     (1, "A", 1, 6, 0), (1, "B", None, 6, 100)])
        diagnostics, figures, mask = self.learn(rows)
        self.assertEqual(figures.index.names, ["adsh", "start", "end"])
        self.assertTrue(mask.index.equals(figures.index))
        self.assertEqual(diagnostics.loc[0, "n_train"], 29)
        self.assertEqual(diagnostics.loc[0, "n_test"], 11)
        self.assertEqual(figures.loc[mask["Total"], "Total"].to_dict(), {
            (0, 1, 6): 6, (0, 4, 6): 7, (0, 4, 9): 8, (1, 1, 6): 0,
        })
        self.assertEqual(figures.loc[(0, 3, 3), "Total"], 9)

    def test_conflicting_values_within_interval(self):
        with self.assertRaisesRegex(ValueError, "conflicting figures"):
            self.learn([(0, "A", 1, 3, 5), (0, "A", 1, 3, 6)])

    def test_batch_boundaries_preserve_first_features_and_detect_conflicts(self):
        from edgarfacts.transforms.applicability import _populate_values

        keys = ["adsh", "start", "end"]
        facts = pd.DataFrame([
            (2, 1, 2, "A", 0), (1, 2, 2, "Feature", 4),
            (1, 2, 2, "Feature", 8), (2, 1, 2, "A", 0),
            (1, 1, 2, "Other", 7),
        ], columns=[*keys, "tag", "value"])
        facts["tag"] = facts["tag"].astype("category")
        index = pd.MultiIndex.from_frame(facts[keys].drop_duplicates())
        columns = pd.Index(["A", "Feature", "Absent"], name="tag")

        def populate():
            return _populate_values(facts, facts.adsh.notna(), keys, "value",
                                    index, columns, {"A"}, batch_size=2)

        expected = pd.DataFrame({"A": [0., None, None], "Feature": [None, 4., None],
                                 "Absent": [float("nan")] * 3})
        pd.testing.assert_frame_equal(pd.DataFrame(populate(), columns=columns),
                                      expected.rename_axis(columns="tag"))
        facts.loc[3, "value"] = 1
        with self.assertRaisesRegex(ValueError, "conflicting figures"):
            populate()

    def test_disk_backing_preserves_results_and_logs_dimensions(self):
        rows = [(i, "A", 1, 3, i) for i in range(20)]
        rows += [(i, "Total", 1, 3, i) for i in range(19)]
        expected = self.learn(rows, min_prediction_probability=1.0)
        self.assertEqual(expected[0].loc[0, "min_prediction_probability"], 1.0)
        with TemporaryDirectory() as folder, self.assertLogs("edgarfacts") as logs:
            actual = self.learn(rows, scratch_dir=folder)
            self.assertTrue(any("20 intervals as synthetic accessions" in msg for msg in logs.output))
            for i in (1, 2):
                pd.testing.assert_frame_equal(actual[i], expected[i])
            self.assertTrue(actual[2].loc[(19, 1, 3), "Total"])
            del actual

    def test_insufficient_scratch_space(self):
        from unittest.mock import patch

        with patch("shutil.disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaisesRegex(OSError, "GB free"):
                self.learn([(0, "A", 1, 3, 5)], scratch_dir=".")

    def test_synthetic_accessions_match_direct_learning(self):
        from edgarfacts import learn_formula_applicability_v2

        sub = pd.DataFrame(dict(adsh=[90, 12], sic=[1234, 5678], version=[2023, 2022]))
        facts = pd.DataFrame([
            (12, "A", 1, 3, 4), (90, "A", 1, 3, 7), (12, "B", 1, 3, 8),
            (12, "A", 3, 3, 11), (90, "B", 1, 3, 10),
        ], columns=["adsh", "tag", "start", "end", "value"], index=[4, 6, 8, 1, 3])
        synthetic = pd.DataFrame(dict(adsh=[0, 1, 0, 2, 1], tag=facts.tag.to_list(),
                                      reported_figure=facts.value.to_list()))
        metadata = pd.DataFrame(dict(adsh=[0, 1, 2], sic=[5678, 1234, 5678],
                                     version=[2022, 2023, 2022]))
        options = dict(formula_ranges={"A": 1, "B": 2}, relevant_tags=["A", "B"],
                       formulas_df=pd.DataFrame([dict(version_from=2022, version_to=2022,
                                                      formula="A-B", selected_tag="A")]),
                       random_state=8, test_size=0.4)
        expected = learn_formula_applicability(df=synthetic, sub=metadata, **options)
        actual = learn_formula_applicability_v2(df=facts, sub=sub, **options)
        pd.testing.assert_frame_equal(actual[0], expected[0])
        for i in (1, 2):
            self.assertEqual(list(actual[i].index), [(12, 1, 3), (90, 1, 3), (12, 3, 3)])
            pd.testing.assert_frame_equal(actual[i].reset_index(drop=True),
                                          expected[i].reset_index(drop=True))

    def test_sparse_storage_matches_dense(self):
        from unittest.mock import patch

        rows = [(i, "A", 1, 3, i) for i in range(20)]
        rows += [(i, "Total", 1, 3, i) for i in range(19)]
        tags = [f"Extra{i}" for i in range(10)]
        expected = self.learn(rows, extra_tags=tags)
        with patch("edgarfacts.transforms.applicability._DENSE_LIMIT", 0):
            with patch("shutil.disk_usage", side_effect=AssertionError):
                actual = self.learn(rows, extra_tags=tags, scratch_dir=".")
        for i in (1, 2):
            pd.testing.assert_frame_equal(actual[i].sparse.to_dense(), expected[i])

    def test_sparse_model_and_intermediate_fills_match_dense(self):
        from unittest.mock import patch
        from edgarfacts import learn_formula_applicability_v2

        rows = []
        for i in range(102):
            rows.append((i, "Source", 1, 2, 5))
            if i < 100:
                rows.extend([(i, "Mid", 1, 2, 10 + i % 2), (i, "Total", 1, 2, 10 + i % 2)])
        facts = pd.DataFrame(rows, columns=["adsh", "tag", "start", "end", "value"])
        sub = pd.DataFrame(dict(adsh=range(102), version=2022, sic=[1000, 2000] * 51))
        formulas = pd.DataFrame([
            (2022, 2022, "Mid-2*Source", "Mid"),
            (2022, 2022, "Total-Mid", "Total"),
        ], columns=["version_from", "version_to", "formula", "selected_tag"])

        def learn():
            return learn_formula_applicability_v2(
                {"Total": 1, "Mid": 2, "Source": 3}, facts, sub,
                ["Total", "Mid", "Source", *[f"Extra{i}" for i in range(12)]],
                formulas_df=formulas, min_child_samples=2,
            )

        expected = learn()
        with patch("edgarfacts.transforms.applicability._DENSE_LIMIT", 0):
            actual = learn()
        pd.testing.assert_frame_equal(actual[0].drop(columns="model"),
                                      expected[0].drop(columns="model"))
        for i in (1, 2):
            pd.testing.assert_frame_equal(actual[i].sparse.to_dense(), expected[i])
        self.assertEqual(actual[1].loc[(100, 1, 2), "Total"], 10)
        self.assertFalse(actual[2].loc[(101, 1, 2), "Total"])


class TestArcPruning(TestCase):
    def learn(self, rules, depths, tags, facts=None):
        sub = pd.DataFrame(dict(adsh=range(20), version=2022, sic=1000))
        if facts is None:
            facts = pd.DataFrame(columns=["adsh", "tag", "reported_figure"])
        columns = ["version_from", "version_to", "formula", "selected_tag"]
        return learn_formula_applicability(
            depths, facts, sub, tags, formulas_df=pd.DataFrame(rules, columns=columns)
        )

    def test_only_useful_passes_and_versions_reach_training(self):
        rules = [
            (2018, 2025, "Mid-Input", "Mid"),
            (2020, 2020, "Total-Mid", "Total"),
            (2022, 2023, "Total-Mid", "Total"),
            (2024, 2025, "Mid-Other", "Mid"),
            (2018, 2025, "Unused-Other", "Unused"),
        ]
        depths = dict(Total=1, Mid=2, Input=2, Other=3, Unused=2)
        diagnostics, figures, _ = self.learn(rules, depths, ["Total"])
        checks = diagnostics[["pass", "selected_tag", "version_from", "version_to"]]
        self.assertEqual(list(checks.itertuples(index=False, name=None)), [
            ("up", "Mid", 2020, 2020),
            ("up", "Mid", 2022, 2023),
            ("up", "Total", 2020, 2020),
            ("up", "Total", 2022, 2023),
        ])
        self.assertEqual(list(figures), ["Input", "Mid", "Total"])

    def test_same_stage_cannot_supply_an_intermediate(self):
        rules = [
            (2022, 2022, "Source-Raw", "Source"),
            (2022, 2022, "Mid-Source", "Mid"),
            (2022, 2022, "Total-Mid", "Total"),
        ]
        diagnostics, _, _ = self.learn(rules, dict(Total=1, Mid=1, Source=1, Raw=1), ["Total"])
        self.assertEqual(list(zip(diagnostics["pass"], diagnostics.selected_tag)),
                         [("up", "Mid"), ("up", "Total"), ("down", "Total")])

    def test_disconnected_rules_are_skipped_before_fact_validation(self):
        facts = pd.DataFrame(dict(adsh=[0, 0, 0], tag=["X", "X", "Total"],
                                  reported_figure=[1, 2, 3]))
        diagnostics, figures, mask = self.learn(
            [(2022, 2022, "X-Y", "X")], dict(X=1, Y=2), ["Total"], facts
        )
        self.assertTrue(diagnostics.empty)
        self.assertEqual(list(figures), ["Total"])
        self.assertEqual(figures.loc[0, "Total"], 3)
        self.assertFalse(mask.to_numpy().any())

    def test_generated_targets_are_pruned_individually(self):
        formulas = pd.DataFrame([dict(version_from=2022, version_to=2022, formula="Total-A-B")])
        facts = pd.DataFrame(dict(adsh=[0, 1], tag=["A", "B"], reported_figure=[4, 5]))
        sub = pd.DataFrame(dict(adsh=[0, 1], version=2022, sic=1000))
        diagnostics, _, _ = learn_formula_applicability(
            dict(Total=1, A=2, B=2), facts, sub, ["Total"], formulas_df=formulas
        )
        self.assertEqual(diagnostics.selected_tag.tolist(), ["Total"])


class TestMandatoryTags(TestCase):
    def test_staged_round_trip(self):
        from unittest.mock import patch
        from edgarfacts import learn_formula_applicability_v2
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        facts = pd.DataFrame([
            (1, "A", 1, 3, 5.), (1, "C", 1, 3, 2.),
            (1, "B", 2, 3, 8.), (1, "C", 2, 3, 1.),
            (2, "A", 1, 3, 0.), (2, "B", 1, 3, 4.), (2, "C", 1, 3, 3.),
            (3, "A", 1, 3, 1.), (3, "C", 1, 3, 2.),
        ], columns=["adsh", "tag", "start", "end", "value"])
        sub = pd.DataFrame(dict(adsh=[1, 2, 3], version=[2023, 2023, 2024], sic=1000))
        formulas = pd.DataFrame(dict(version_from=2023, version_to=2023,
                                     formula=["Mid-A-B", "Total-Mid-C"]))
        targets = ["Total", "B"]
        with patch("lightgbm.LGBMClassifier.fit", side_effect=AssertionError):
            checks, filled, mask = learn_formula_applicability_v2(
                {"Total": 1, "Mid": 2, "C": 2, "A": 3, "B": 3},
                facts, sub, targets, formulas_df=formulas,
                special_formulas={"Mid-A-B": "B", "Total-Mid-C": ""},
            )
        self.assertNotIn("B", checks.selected_tag.values)
        self.assertTrue(checks.model.isna().all())
        self.assertTrue(checks.status.eq("mandatory_tags").all())
        self.assertEqual(filled.at[(1, 1, 3), "Total"], 7)
        self.assertEqual(filled.at[(2, 1, 3), "Total"], 7)
        self.assertEqual(mask["Total"].sum(), 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            save_applicability_json(checks, targets, path)
            plan = load_applicability_json(path)
        result = apply_applicability_plan(facts.assign(is_computed=0), sub, plan,
                                          min_prediction_probability=1.0)
        totals = result.loc[result.tag == "Total"].set_index(["adsh", "start", "end"])
        self.assertEqual(totals.value.to_dict(), {(1, 1, 3): 7, (2, 1, 3): 7})
        self.assertTrue(totals.is_computed.eq(1).all())

    def test_exact_order_and_validation(self):
        learner = TestIntervalApplicability().learn
        rows = [(1, "A", 1, 3, 5.), (2, "B", 1, 3, 6.)]
        checks, _, mask = learner(rows, special_formulas={"Total-B-A": "B"})
        self.assertFalse(checks.accepted.any())
        self.assertFalse(mask["Total"].any())
        for tags in ("A, B", "B,", "Unknown", "A\tB"):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                learner(rows, special_formulas={"Total-A-B": tags})

    def test_mixed_model_and_mandatory_rules(self):
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        sub = pd.DataFrame(dict(adsh=range(101), version=2023, sic=[1000, 2000] * 50 + [1000]))
        facts = pd.DataFrame(
            [(i, "Source", 5.) for i in range(101)]
            + [(i, "Total", 10. + i % 2) for i in range(100)],
            columns=["adsh", "tag", "reported_figure"],
        )
        formulas = pd.DataFrame([
            (2023, 2023, "Mid-Source", "Mid"),
            (2023, 2023, "Total-2*Mid", "Total"),
        ], columns=["version_from", "version_to", "formula", "selected_tag"])
        checks, filled, _ = learn_formula_applicability(
            {"Source": 3, "Mid": 2, "Total": 1}, facts, sub, ["Total"],
            formulas_df=formulas, special_formulas={"Mid-Source": ""}, min_child_samples=2,
        )
        self.assertEqual(filled.at[100, "Total"], 10.)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.json"
            self.assertEqual(save_applicability_json(checks, ["Total"], path), 2)
            plan = load_applicability_json(path)
        rows = facts.rename(columns={"reported_figure": "value"}).assign(start=1, end=3, is_computed=0)
        result = apply_applicability_plan(rows, sub, plan)
        self.assertEqual(result.loc[(result.adsh == 100) & (result.tag == "Total"), "value"].item(), 10.)


class TestDebugLearner(TestCase):
    def test_quiet_staged_learning_and_replay(self):
        from unittest.mock import patch
        from edgarfacts import learn_formula_applicability_v2, learn_formula_applicability_v2_debug
        from edgarfacts.transforms.figures_debug import _apply_applicability_plan_debug

        facts = pd.DataFrame([
            (1, "A", 1, 3, 5.), (1, "B", 2, 3, 8.),
            (1, "C", 1, 3, 2.), (1, "C", 2, 3, 1.),
        ], columns=["adsh", "tag", "start", "end", "value"])
        sub = pd.DataFrame(dict(adsh=[1], version=2023, sic=1000))
        options = dict(
            formula_ranges={"Total": 1, "Mid": 2, "C": 2, "A": 3, "B": 3},
            df=facts, sub=sub, relevant_tags=["Total"],
            formulas_df=pd.DataFrame(dict(version_from=2023, version_to=2023,
                                          formula=["Mid-A-B", "Total-Mid-C"])),
            special_formulas={"Mid-A-B": "B", "Total-Mid-C": ""},
        )
        with patch("edgarfacts.transforms.applicability.logger") as logger:
            debug = learn_formula_applicability_v2_debug(**options)
            self.assertIn("Mid", debug[0].selected_tag.values)
            self.assertIn("Total", debug[0].selected_tag.values)
            for tags in (None, ["Total"], ["Mid", "Total"], [], ["Unknown"]):
                with self.subTest(report_tags=tags):
                    report, figures, mask = learn_formula_applicability_v2_debug(
                        **options, report_tags=tags
                    )
                    expected = debug[0]
                    if tags is not None:
                        expected = expected.loc[expected.selected_tag.isin(tags)]
                    pd.testing.assert_frame_equal(report, expected)
                    pd.testing.assert_frame_equal(figures, debug[1])
                    pd.testing.assert_frame_equal(mask, debug[2])
            with self.assertRaises(ValueError):
                learn_formula_applicability_v2_debug(**options, min_true=0)
            logger.info.assert_not_called()
            normal = learn_formula_applicability_v2(**options)
            logger.info.assert_called()
        for actual, expected in zip(debug, normal):
            pd.testing.assert_frame_equal(actual, expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            save_applicability_json(debug[0], ["Total"], path)
            plan = load_applicability_json(path)
        with patch("builtins.print"):
            logger.reset_mock()
            replay = _apply_applicability_plan_debug(facts.assign(is_computed=0), sub, plan, logger=logger)
            logger.info.assert_not_called()
        totals = replay.loc[replay.tag == "Total"]
        self.assertEqual(totals.start.tolist(), [1])
        self.assertEqual(totals.value.tolist(), [7.])
