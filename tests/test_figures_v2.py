import logging
import unittest

import numpy as np
import pandas as pd

from edgarfacts import build_base_figures_v2

FACT_COLUMNS = ["adsh", "tag", "start", "end", "value"]
SHARES = "EntityCommonStockSharesOutstanding"
Q1, Q2, Q3, Q4 = "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"
Q2_START, Q3_START = "2023-04-01", "2023-07-01"


def submissions(*rows):
    sub = pd.DataFrame(rows, columns=["adsh", "ticker", "period", "accepted"])
    sub["ticker"] = sub["ticker"].astype("category")
    sub["cik"] = sub["ticker"].cat.codes + 1
    sub["amendment_adsh"] = 0
    sub["is_amended"] = False
    return sub


def build(sub, rows, corrections=(), relevant_tags=None, **options):
    facts = pd.DataFrame(rows, columns=FACT_COLUMNS)
    facts["tag"] = facts["tag"].astype("category")
    outliers = pd.DataFrame(corrections, columns=FACT_COLUMNS[:-1] + ["true_value"])
    return build_base_figures_v2(
        logging.getLogger(__name__), facts, sub, outliers, relevant_tags=relevant_tags, **options
    )


class QuarterlyFiguresTests(unittest.TestCase):
    def setUp(self):
        self.sub = submissions(
            (3, "A", Q3, "2023-10-15"),
            (1, "A", Q1, "2023-04-15"),
            (2, "A", Q2, "2023-07-15"),
            (4, "B", Q3, "2023-10-15"),
        )

    def test_infer_quarter_across_cik_change(self):
        sub = submissions(
            (1, "xom", Q1, Q1), (2, "xom", Q2, Q2), (3, "xom", Q3, Q3)
        ).assign(cik=[34088, 34088, 2115436])
        figures, _ = build(sub, [
            (2, "Revenue", Q2_START, Q2, 40), (3, "Revenue", Q2_START, Q3, 100)
        ])
        quarter = figures.loc[figures["adsh"] == 3]
        self.assertEqual(quarter["start"].item(), pd.Timestamp(Q3_START))
        self.assertEqual(quarter["value"].item(), 60)
        self.assertEqual(quarter["is_computed"].item(), 1)

    def test_invalid_fact_dates_are_ignored(self):
        valid = [(3, "Revenue", Q2_START, Q3, 100), (2, "Revenue", Q2_START, Q2, 40)]
        expected, expected_sub = build(self.sub, valid)
        invalid = [
            (3, SHARES, "6016-06-30", "6016-06-30", 123),
            (3, "Revenue", "1800-01-01", Q3, 12),
            (3, "Revenue", Q3_START, "2101-01-01", 13),
            (3, "Revenue", Q3, Q3_START, 14),
            (3, "Revenue", None, Q3, 15),
        ]
        for as_seconds in (True, False):
            with self.subTest(as_seconds=as_seconds):
                facts = pd.DataFrame(invalid + valid, columns=FACT_COLUMNS)
                if as_seconds:
                    for col in ("start", "end"):
                        facts[col] = facts[col].astype("datetime64[s]")
                else:
                    facts.loc[1, "start"] = "invalid"
                original = facts.copy()
                figures, sub = build_base_figures_v2(
                    logging.getLogger(__name__), facts, self.sub,
                    pd.DataFrame(columns=FACT_COLUMNS[:-1] + ["true_value"]),
                )
                pd.testing.assert_frame_equal(figures, expected, check_dtype=False, check_categorical=False)
                pd.testing.assert_frame_equal(sub, expected_sub)
                pd.testing.assert_frame_equal(facts, original)

    def test_all_invalid_dates_return_empty_results(self):
        figures, sub = build(self.sub, [(3, SHARES, "6016-06-30", "6016-06-30", 10)])
        self.assertTrue(figures.empty)
        self.assertTrue(sub.empty)

    def test_exact_windows_per_ticker_and_tag_filter(self):
        rows = [
            (3, "Cash", Q3, Q3, 10),
            (3, "Revenue", Q3_START, Q3, 20),
            (3, "Costs", Q2, Q3, 30),
            (1, "Cash", Q1, Q1, 40),
            (4, "Cash", Q3, Q3, 50),
            (2, "Cash", Q2, Q2, 60),
        ]
        self.sub.index = [9, 8, 7, 6]
        self.sub["extra"] = "preserved"
        figures, sub = build(self.sub, rows)
        self.assertEqual(list(figures), FACT_COLUMNS + ["is_computed"])
        self.assertIsInstance(figures["tag"].dtype, pd.CategoricalDtype)
        self.assertFalse(figures["is_computed"].any())
        self.assertCountEqual(figures["value"], [10, 20, 60])
        pd.testing.assert_frame_equal(sub.drop(columns="start"), self.sub.loc[[9, 7]])
        self.assertEqual(sub["start"].tolist(), [pd.Timestamp(Q3_START), pd.Timestamp(Q2_START)])

        for tags in (["Revenue"], np.array(["Revenue"]), pd.Series(["Revenue"]), []):
            with self.subTest(tags=tags):
                figures, sub = build(self.sub, rows, relevant_tags=tags)
                self.assertEqual(list(figures), FACT_COLUMNS + ["is_computed"])
                self.assertEqual(figures["tag"].tolist(), list(tags))
                self.assertEqual(sub["adsh"].tolist(), [3] if len(tags) else [])

    def test_most_frequent_duration_end_per_ticker_sets_both_window_boundaries(self):
        rows = [
            (2, "Sales", Q2_START, "2023-06-24", 10),
            (3, "Costs", Q2_START, "2023-06-24", 20),
            (2, "Sales", Q2_START, Q2, 30),
            (2, "Cash", Q2, Q2, 40),
            (4, "Sales", Q2_START, Q2, 50),
            (3, "Sales", "2023-06-25", "2023-09-24", 60),
        ]
        figures, kept = build(self.sub, rows)
        self.assertCountEqual(figures["value"], [10, 20, 60])
        self.assertEqual(kept["period"].tolist(), [Q3, Q2])
        self.assertEqual(kept["start"].tolist(), list(pd.to_datetime(["2023-06-25", Q2_START])))

    def test_latest_tied_end_wins_and_dates_outside_seven_days_are_ignored(self):
        rows = [
            (2, "Sales", Q2_START, "2023-06-29", 10),
            (2, "Sales", Q2_START, Q2, 20),
        ]
        for date in ("2023-06-23", "2023-07-01"):
            rows.extend([(2, "Sales", Q2_START, date, 30), (2, "Costs", Q2_START, date, 40)])
        figures, _ = build(self.sub, rows)
        self.assertEqual(figures["value"].tolist(), [20])

    def test_latest_shares_per_filing_even_without_a_window(self):
        date = "2023-07-10"
        rows = [
            (2, SHARES, date, date, 20),
            (2, SHARES, Q2, Q2, 15),
            (3, SHARES, date, date, 30),
            (4, SHARES, Q3, Q3, 40),
            (2, "Cash", date, date, 50),
        ]
        figures, kept = build(self.sub, rows)
        self.assertCountEqual(
            list(figures[FACT_COLUMNS].itertuples(index=False, name=None)),
            [
                (2, SHARES, pd.Timestamp(date), pd.Timestamp(date), 20),
                (3, SHARES, pd.Timestamp(date), pd.Timestamp(date), 30),
                (4, SHARES, pd.Timestamp(Q3), pd.Timestamp(Q3), 40),
            ],
        )
        self.assertFalse(figures["is_computed"].any())
        self.assertEqual(kept["adsh"].tolist(), [3, 2, 4])
        self.assertTrue(pd.isna(kept.set_index("adsh").at[4, "start"]))

    def test_custom_shares_tag_uses_corrected_and_filtered_facts(self):
        rows = [
            (3, "Shares", Q3, Q3, 30),
            (3, "Shares", Q1, Q1, 10),
            (3, SHARES, Q1, Q1, 50),
        ]
        corrections = [(3, "Shares", Q3, Q3, np.nan), (3, "Shares", Q1, Q1, 12)]
        figures, _ = build(self.sub, rows, corrections, shares_outstanding_tag="Shares")
        self.assertEqual(figures["tag"].tolist(), ["Shares"])
        self.assertEqual(figures["value"].tolist(), [12])

        filtered, _ = build(self.sub, rows, relevant_tags=["Shares"])
        self.assertEqual(filtered["value"].tolist(), [30])

    def test_window_length_limits_and_gaps(self):
        dates = pd.Timestamp("2020-01-01") + pd.to_timedelta([0, 84, 169, 265, 362], unit="D")
        sub = submissions(*[(i, "A", d, d) for i, d in enumerate(dates)])
        figures, _ = build(sub, [(i, "Cash", d, d, i) for i, d in enumerate(dates)])
        self.assertCountEqual(figures["adsh"], [2, 3])

    def test_ytd_uses_corrected_values_and_never_replaces_direct_quarters(self):
        rows = [
            (3, "Sales", Q2_START, Q3, 100),
            (2, "Sales", Q2_START, Q2, 40),
            (3, "Sales", Q3, Q3, 12),
            (3, "Costs", Q2_START, Q3, 80),
            (2, "Costs", Q2_START, Q2, 50),
            (2, "Costs", Q3_START, Q3, 25),
        ]
        figures, sub = build(self.sub, rows, [(2, "Sales", Q2_START, Q2, 35)])
        self.assertCountEqual(figures["value"], [65, 12, 25, 35, 50])
        computed = figures.loc[figures["is_computed"].eq(1)]
        self.assertEqual(
            computed[FACT_COLUMNS].values.tolist(),
            [[3, "Sales", pd.Timestamp(Q3_START), pd.Timestamp(Q3), 65.0]],
        )
        self.assertEqual(sub["adsh"].tolist(), [3, 2])

    def test_ytd_requires_matching_prior_total_and_valid_boundaries(self):
        sub = submissions(
            (5, "A", "2022-12-31", "2023-02-01"),
            (1, "A", Q1, "2023-04-15"),
            (2, "A", Q2, "2023-07-15"),
            (3, "A", Q3, "2023-10-15"),
            (4, "B", Q3, "2023-10-15"),
        )
        rows = [
            (3, "Sales", "2023-01-01", Q3, 100),
            (2, "Other", "2023-01-01", Q2, 10),
            (4, "Sales", "2023-01-01", Q2, 20),
            (2, "Sales", Q1, Q2, 30),
            (2, "Sales", "2023-01-01", "2023-06-29", 40),
            (2, "Sales", "2023-01-01", Q2, np.nan),
            (3, "Costs", "2023-03-30", Q3, 80),
            (2, "Costs", "2023-03-30", Q2, 50),
        ]
        figures, sub = build(sub, rows)
        self.assertTrue(figures.empty)
        self.assertTrue(sub.empty)

    def test_ytd_duration_limit_and_competing_filings(self):
        start = pd.Timestamp("2022-12-31")
        for days in (375, 376):
            with self.subTest(days=days):
                end = start + pd.Timedelta(days=days)
                quarter_start = end - pd.Timedelta(days=90)
                previous_end = quarter_start - pd.Timedelta(days=1)
                sub = submissions(
                    (1, "A", start - pd.Timedelta(days=1), "2023-02-01"),
                    (2, "A", start + pd.Timedelta(days=90), "2023-05-01"),
                    (3, "A", quarter_start, "2023-11-01"),
                    (4, "A", end, "2024-02-01"),
                    (5, "A", end, "2024-02-02"),
                )
                rows = [
                    (2, "Sales", start, previous_end, 75),
                    (3, "Sales", start, previous_end, 50),
                    (4, "Sales", start, end, 100),
                    (5, "Sales", start, end, 115),
                ]
                figures, kept = build(sub, rows)
                # Filing 2 precedes the prior total's end. Filing 3 is a day late.
                self.assertEqual(figures["value"].tolist(), [40] if days == 375 else [])
                self.assertEqual(kept["adsh"].tolist(), [5] if days == 375 else [])

    def test_filing_priority_for_each_tag(self):
        sub = submissions(
            (1, "A", Q1, "2025-01-01"),
            (2, "A", Q2, "2023-07-01"),
            (3, "A", Q2, "2023-07-02"),
            (4, "A", Q3, "2023-10-01"),
            (5, "A", Q3, "2023-10-02"),
            (6, "A", Q4, "2024-02-01"),
            (7, "A", "2024-03-31", "2024-01-01"),
        )
        rows = [(i, "Exact", Q3, Q3, i) for i in [3, 4, 5, 6]]
        rows += [(i, "Earlier", Q3_START, Q3, i) for i in [1, 2, 3, 6]]
        rows += [(i, "Fallback", Q3, Q3, i) for i in [6, 7]]
        figures, kept = build(sub, rows)
        self.assertEqual(
            figures.set_index("tag")["adsh"].to_dict(), {"Exact": 5, "Earlier": 3, "Fallback": 6}
        )
        self.assertEqual(kept["adsh"].tolist(), [3, 5, 6])
        self.assertEqual(
            kept["start"].tolist(), list(pd.to_datetime([Q2_START, Q3_START, "2023-10-01"]))
        )

    def test_amendment_copy_then_conflict_removal_then_corrections(self):
        sub = submissions(
            (1, "A", Q1, "2023-04-15"),
            (2, "A", Q2, "2023-07-15"),
            (3, "A", Q2, "2023-07-20"),
        )
        sub.loc[1, "amendment_adsh"] = 3
        sub.loc[1, "is_amended"] = True
        rows = [
            (2, "Sales", Q2_START, Q2, 80),
            (2, "Costs", Q2_START, Q2, 20),
            (2, "Costs", Q2_START, Q2, 30),
        ]
        corrections = [(3, "Sales", Q2_START, Q2, 90), (3, "Costs", Q2_START, Q2, 40)]
        figures, kept = build(sub, rows, corrections)
        self.assertEqual(figures["value"].tolist(), [90])
        self.assertEqual(kept["adsh"].tolist(), [3])


class FormulaFiguresTests(unittest.TestCase):
    def setUp(self):
        self.sub = submissions(
            (1, "A", Q1, "2023-04-15"),
            (2, "A", Q2, "2023-07-15"),
            (3, "A", Q3, "2023-10-15"),
            (4, "A", Q3, "2023-10-20"),
        ).assign(version=2023)
        self.arcs = pd.DataFrame(
            [(2023, 2023, "Total-A-B", "Total", "[A,B]")],
            columns=["version_from", "version_to", "formula", "selected_tag", "true_paths"],
        )

    def test_arcs_use_corrected_and_inferred_values_within_each_interval(self):
        rows = [
            (3, "A", Q2_START, Q3, 100),
            (2, "A", Q2_START, Q2, 40),
            (3, "B", Q3_START, Q3, 10),
            (3, "A", Q3, Q3, 2),
            (3, "B", Q3, Q3, 3),
            (3, "A", Q2_START, Q2, 20),
            (4, "B", Q2_START, Q2, 5),
        ]
        figures, sub = build(self.sub, rows, [(3, "B", Q3_START, Q3, 11)], arcs_df=self.arcs)
        self.assertEqual(list(figures), FACT_COLUMNS + ["is_computed"])
        self.assertEqual(figures["tag"].tolist(), ["Total", "Total"])
        self.assertTrue(figures["is_computed"].all())
        self.assertEqual(
            figures.set_index("start")["value"].to_dict(),
            {pd.Timestamp(Q3_START): 71.0, pd.Timestamp(Q3): 5.0},
        )
        self.assertEqual(sub["adsh"].tolist(), [3])

    def test_keep_sources_together_and_prefer_reported_targets_across_filings(self):
        rows = [
            (3, "A", Q3_START, Q3, 2),
            (3, "B", Q3_START, Q3, 3),
            (4, "B", Q3_START, Q3, 6),
            (3, "Total", Q3, Q3, 99),
            (4, "A", Q3, Q3, 10),
            (4, "B", Q3, Q3, 11),
        ]
        figures, sub = build(self.sub, rows, arcs_df=self.arcs)
        self.assertEqual(figures.set_index("is_computed")["value"].to_dict(), {False: 99, True: 5})
        self.assertEqual(sub["adsh"].tolist(), [3])

    def test_builtin_instant_and_input_tag_filter(self):
        rows = [(2, "AssetsCurrent", Q2, Q2, 12), (2, "AssetsNoncurrent", Q2, Q2, 30)]
        figures, _ = build(self.sub, rows, arcs_df="built-in")
        self.assertIsInstance(figures["tag"].dtype, pd.CategoricalDtype)
        assets = figures.loc[figures["tag"] == "Assets"]
        self.assertEqual(assets["value"].tolist(), [42.0])
        self.assertEqual(assets["is_computed"].tolist(), [True])
        self.assertTrue((assets["start"] == assets["end"]).all())

        filtered, _ = build(self.sub, rows, relevant_tags=["AssetsCurrent"], arcs_df="built-in")
        self.assertEqual(filtered["tag"].tolist(), ["AssetsCurrent"])

    def test_builtin_arcs_keep_latest_reported_shares_alongside_computed_tags(self):
        date = "2023-07-10"
        rows = [
            (2, "AssetsCurrent", Q2, Q2, 12),
            (2, "AssetsNoncurrent", Q2, Q2, 30),
            (2, SHARES, Q2, Q2, 15),
            (2, SHARES, date, date, 20),
        ]
        figures, _ = build(self.sub, rows, arcs_df="built-in")
        self.assertIsInstance(figures["tag"].dtype, pd.CategoricalDtype)
        self.assertEqual(figures.loc[figures["tag"] == "Assets", "value"].tolist(), [42])
        shares = figures.loc[figures["tag"] == SHARES]
        self.assertEqual(shares["value"].tolist(), [20])
        self.assertFalse(shares["is_computed"].any())

    def test_version_only_required_for_arcs(self):
        rows = [(2, "A", Q2, Q2, 1)]
        sub = self.sub.drop(columns="version")
        self.assertEqual(build(sub, rows)[0]["value"].tolist(), [1])
        with self.assertRaisesRegex(ValueError, "version"):
            build(sub, rows, arcs_df=self.arcs)
        with self.assertRaisesRegex(ValueError, "built-in"):
            build(sub, rows, arcs_df="other")
        with self.assertRaisesRegex(TypeError, "arcs_df"):
            build(sub, rows, arcs_df=True)


class ApplicabilityPlanTests(unittest.TestCase):
    def load(self, rules, features=(), sic=False, conditional=()):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from edgarfacts import load_applicability_json

        with TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            data = dict(feature_tags=features, uses_sic=sic, rules=rules)
            if conditional:
                data["conditional_rules"] = conditional
            path.write_text(json.dumps(data))
            return load_applicability_json(path)

    def rule(self, stage, order, formula, target, start=2023, end=2023):
        return dict(stage=stage, order=order, version_from=start, version_to=end,
                    formula=formula, selected_tag=target, is_dummy=True, model_text=None)

    def test_debug_target_filter_only_changes_traces(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from edgarfacts import build_base_figures_v2_debug

        sub = submissions((1, "A", Q1, Q1), (2, "A", Q2, Q2)).assign(version=2023)
        facts = pd.DataFrame([(2, "A", Q2, Q2, 7.)], columns=FACT_COLUMNS)
        corrections = pd.DataFrame(columns=FACT_COLUMNS[:-1] + ["true_value"])
        rules = [self.rule(1, 1, "Mid-A", "Mid"), self.rule(2, 2, "Result-Mid", "Result")]
        arcs = pd.DataFrame(rules).assign(true_paths=["[A]", "[Mid]"])

        def run(**options):
            output = StringIO()
            with redirect_stdout(output):
                result = build_base_figures_v2_debug(
                    logging.getLogger(__name__), facts, sub, corrections, **options
                )
            return result, output.getvalue().splitlines()

        for options in (dict(applicability_plan=self.load(rules)), dict(arcs_df=arcs)):
            baseline, lines = run(**options)
            self.assertTrue(any("target=Mid " in line for line in lines))
            self.assertTrue(any("target=Result " in line for line in lines))
            self.assertEqual(baseline[0].loc[baseline[0].tag == "Result", "value"].item(), 7.)
            for tags in (None, ["Result"], ["Mid", "Result"], [], ["Unknown"]):
                result, traces = run(report_tags=tags, **options)
                self.assertEqual(traces, [
                    line for line in lines if tags is None or any(f"target={tag} " in line for tag in tags)
                ])
                for actual, expected in zip(result, baseline):
                    pd.testing.assert_frame_equal(actual, expected)

    def test_priority_snapshot_and_interval_isolation(self):
        plan = self.load([
            self.rule(8, 1, "Result-Mid-Missing", "Result"),
            self.rule(3, 5, "Mid-B", "Mid"),
            self.rule(3, 2, "2*Mid-A-A", "Mid"),
            self.rule(3, 3, "Early-Mid", "Early"),
            self.rule(3, 2, "Mid-B", "Mid", 2025, 2026),
        ])
        sub = submissions((9, "A", "2022-12-31", Q1), (1, "A", Q1, Q1), (2, "A", Q2, Q2)).assign(version=2023)
        rows = [(2, "A", Q2, Q2, 0), (2, "B", Q2, Q2, 7),
                (2, "B", Q2_START, Q2, 9), (1, "Result", Q1, Q1, 42)]
        for _ in range(2):
            figures, _ = build(sub, rows, relevant_tags=["Result", "Early"], applicability_plan=plan)
            self.assertEqual(figures["tag"].tolist(), ["Result"] * 3)
            self.assertEqual(figures.set_index("start")["value"].to_dict(), {
                pd.Timestamp(Q2): 0, pd.Timestamp(Q2_START): 9, pd.Timestamp(Q1): 42,
            })
            self.assertEqual(figures["is_computed"].sum(), 2)

    def test_invalid_target(self):
        with self.assertRaisesRegex(ValueError, "coefficient"):
            self.load([self.rule(1, 1, "A-A+B", "A")])

    def test_feature_layout_and_strict_threshold(self):
        from unittest.mock import patch

        rule = self.rule(1, 1, "Total-A", "Total")
        rule.update(is_dummy=False, model_text="test")
        with patch("lightgbm.Booster") as booster:
            model = booster.return_value
            model.num_feature.return_value = 4
            with self.assertRaisesRegex(ValueError, "Feature count"):
                self.load([rule], ["A"])
            plan = self.load([rule], ["Z", "Total", "A"], True)
        model.predict.side_effect = lambda x, **kw: np.where(np.isnan(x[:, -1]), .5, .51)
        sub = submissions((2, "B", Q2, Q2), (1, "A", Q2, Q2), (3, "A", Q1, Q1), (4, "B", Q1, Q1)).assign(
            version=2023, sic=[None, "1234", None, None]
        )
        figures, _ = build(sub, [(1, "A", Q2, Q2, 0), (2, "A", Q2, Q2, 2)],
                           relevant_tags=["Total"], applicability_plan=plan)
        self.assertEqual(figures["adsh"].tolist(), [1])
        np.testing.assert_equal(model.predict.call_args.args[0],
                                np.array([[1, 0, 0, 1234], [1, 0, 0, np.nan]]))

        filtered, _ = build(
            sub, [(1, "A", Q2, Q2, 0)], relevant_tags=["Total"],
            applicability_plan=plan, min_prediction_probability=0.51,
        )
        self.assertTrue(filtered.empty)
        with self.assertRaisesRegex(ValueError, "min_prediction_probability"):
            build(sub, [], applicability_plan=plan, min_prediction_probability=1.1)

    def test_shared_filings_resolve_sic_independently_of_version(self):
        from unittest.mock import patch
        from edgarfacts.transforms.compute.applicability_plan import apply_applicability_plan

        rule = self.rule(1, 1, "Total-A", "Total")
        rule.update(is_dummy=False, model_text="test")
        with patch("lightgbm.Booster") as booster:
            model = booster.return_value
            model.num_feature.return_value = 2
            model.predict.side_effect = lambda x, **kw: np.ones(len(x))
            plan = self.load([rule], ["A"], True)

        facts = pd.DataFrame(dict(adsh=[1, 2, 3, 4, 5], start=1, end=1, tag="A",
                                  value=5.0, is_computed=False))
        sub = pd.DataFrame({
            "adsh": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "version": [2023] * 9 + [2024],
            "sic": [1000, 2000, None, 3000, 4000, 4000, None, None, 5000, 5000],
        })
        result = apply_applicability_plan(facts, sub, plan)
        self.assertEqual(result.loc[result.is_computed.eq(1), "adsh"].tolist(), [1, 2, 3, 4])
        np.testing.assert_equal(model.predict.call_args.args[0][:, -1],
                                np.array([np.nan, 3000, 4000, np.nan]))

    def test_arc_progress_uses_caller_logger(self):
        plan = self.load([self.rule(i, 1, "Total-A", "Total") for i in range(20)])
        sub = submissions((1, "A", Q1, Q1), (2, "A", Q2, Q2)).assign(version=2023)
        rows = [(2, "A", Q2, Q2, 1)]
        with self.assertLogs(__name__, level="INFO") as logs:
            build(sub, rows, applicability_plan=plan)
        messages = [r.getMessage() for r in logs.records if "arc computation" in r.getMessage().lower()]
        self.assertEqual(messages[0], "Starting arc computation")
        self.assertEqual(len(messages), 11)
        self.assertIn("10% complete", messages[1])
        self.assertIn("100% complete", messages[-1])
        with self.assertLogs(__name__, level="INFO") as logs:
            build(sub, rows)
        self.assertFalse(any("arc computation" in r.getMessage().lower() for r in logs.records))

    def test_fallbacks_are_terminal_and_standard_predictions_win(self):
        from unittest.mock import patch

        def learned(stage, target):
            return dict(self.rule(stage, 1, target + "-A", target),
                        model_text="test", is_dummy=False)

        with patch("lightgbm.Booster") as booster:
            model = booster.return_value
            model.num_feature.return_value = 1
            plan = self.load([
                learned(1, "Low"), learned(1, "Better"),
                self.rule(2, 1, "Leak-Low", "Leak"),
                self.rule(2, 2, "Better-2*A", "Better"),
                self.rule(3, 1, "Normal-Better", "Normal"),
            ], features=["Low"], conditional=[
                learned(1, "Check"),
                self.rule(2, 1, "Fallback-Normal", "Fallback"),
                self.rule(3, 1, "Chain-Fallback", "Chain"),
                self.rule(4, 1, "Low-3*A", "Low"),
                self.rule(5, 1, "ConditionalLeak-Low", "ConditionalLeak"),
            ])
        model.predict.return_value = np.array([0.8])
        sub = submissions((1, "A", Q1, Q1), (2, "A", Q2, Q2)).assign(version=2023)
        figures, _ = build(
            sub, [(2, "A", Q2, Q2, 5)], applicability_plan=plan,
            min_prediction_probability=0.8, conditional_min_prediction_probability=0.6,
        )
        self.assertTrue(pd.api.types.is_integer_dtype(figures.is_computed))
        self.assertEqual(figures.set_index("tag").is_computed.to_dict(),
                         dict(A=0, Better=1, Normal=1, Low=2, Check=2, Fallback=2))
        self.assertEqual(figures.set_index("tag").value.to_dict(),
                         dict(A=5, Better=10, Normal=10, Low=5, Check=5, Fallback=10))
        # The conditional model must still see Low as missing.
        np.testing.assert_array_equal(model.predict.call_args.args[0], [[1.0]])

    def test_lower_probability_boundary_and_disabled_fallback(self):
        from unittest.mock import patch

        with patch("lightgbm.Booster") as booster:
            model = booster.return_value
            model.num_feature.return_value = 1
            plan = self.load([dict(self.rule(1, 1, "Total-A", "Total"),
                                   model_text="test", is_dummy=False)], features=["A"])
        sub = submissions((1, "A", Q1, Q1), (2, "A", Q2, Q2)).assign(version=2023)
        for floor, score in [(None, 0.7), (0.6, 0.6), (0.6, 0.5)]:
            model.predict.return_value = np.array([score])
            figures, _ = build(
                sub, [(2, "A", Q2, Q2, 5)], applicability_plan=plan,
                min_prediction_probability=0.8, conditional_min_prediction_probability=floor,
            )
            self.assertEqual(figures.tag.tolist(), ["A"])
        with self.assertRaisesRegex(ValueError, "conditional_min_prediction_probability"):
            build(sub, [], applicability_plan=plan, conditional_min_prediction_probability=0.9)
