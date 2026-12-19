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
        filled = result[result.is_computed]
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
        filled = result[result.is_computed]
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
        filled = result[result.is_computed]
        self.assertEqual(filled.adsh.tolist(), [201, 202, 203])
        self.assertEqual(filled.value.tolist(), [-0.75, 0.0, 0.75])


class TestIntervalApplicability(TestCase):
    def learn(self, rows, **kwargs):
        from edgarfacts import learn_formula_applicability_v2

        sub = pd.DataFrame(dict(adsh=range(20), version=2023, sic=1000))
        facts = pd.DataFrame(rows, columns=["adsh", "tag", "start", "end", "value"])
        formulas = pd.DataFrame([dict(version_from=2023, version_to=2023,
                                      formula="Total-A-B", selected_tag="Total")])
        return learn_formula_applicability_v2(
            {"Total": 1, "A": 2, "B": 2}, facts, sub, ["Total", "A", "B"],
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
        self.assertEqual(diagnostics.loc[0, "n_train"], 30)
        self.assertEqual(diagnostics.loc[0, "n_test"], 10)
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
        expected = self.learn(rows)
        with TemporaryDirectory() as folder, self.assertLogs("edgarfacts") as logs:
            actual = self.learn(rows, scratch_dir=folder)
            self.assertTrue(any("20 intervals x 3 tags" in msg for msg in logs.output))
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
