import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from edgarfacts import extract_submissions_and_facts
from edgarfacts.extract import pipeline
from edgarfacts.extract.pipeline import (
    determine_delta_first_period,
    extract_submissions_and_facts_delta,
    normalize_submission_dtypes,
)
from edgarfacts.extract.submissions_bulk import repair_version


class ExtractTickerListTests(unittest.TestCase):
    def setUp(self):
        self.tickers = pd.DataFrame(
            {"cik": [1, 2, 3], "ticker": pd.Categorical(["msft", "aapl", "tsla"])}
        )
        self.periods = [(2025, 1), (2025, 2), (2025, 3)]
        self.facts = pd.DataFrame(
            {
                "adsh": [101, 102, 103],
                "tag": "Revenue",
                "start": pd.Timestamp("2025-01-01"),
                "end": pd.Timestamp("2025-03-31"),
                "value": 10.0,
            }
        )
        self.submissions = pd.DataFrame(
            {
                "adsh": [101, 102, 103],
                "cik": [1, 2, 3],
                "sic": 1234,
                "form": "10-Q",
                "period": pd.Timestamp("2025-03-31"),
                "accepted": pd.Timestamp("2025-05-01"),
                "file": "report.htm",
                "version": 2025,
            }
        )

    def test_full_run_selects_companies_and_quarterly_files(self):
        for kwargs, ciks, periods in [
            ({}, [1, 2, 3], self.periods),
            ({"ticker_list": None}, [1, 2, 3], self.periods),
            ({"ticker_list": ["AAPL", "tsla"]}, [2, 3], self.periods[-2:]),
        ]:
            selected = self.submissions[self.submissions["cik"].isin(ciks)]
            facts = self.facts[self.facts["adsh"].isin(selected["adsh"])]
            with (
                self.subTest(kwargs=kwargs),
                patch.object(pipeline, "read_tickers", return_value=self.tickers),
                patch.object(pipeline, "read_periods", return_value=self.periods),
                patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
                patch.object(pipeline, "load_facts", return_value=facts) as load,
                patch.object(pipeline, "read_submissions_parallel", return_value=selected) as fsd,
                patch.object(
                    pipeline, "read_submissions_2", return_value=selected.drop(columns="version")
                ) as bulk,
                patch.object(pipeline, "read_missing_figures_2", return_value=facts),
            ):
                df, sub = extract_submissions_and_facts(Mock(), **kwargs)

                np.testing.assert_array_equal(load.call_args.args[0], ciks)
                self.assertEqual(fsd.call_args.args[0], periods)
                np.testing.assert_array_equal(fsd.call_args.args[2], ciks)
                np.testing.assert_array_equal(bulk.call_args.args[0], ciks)
                self.assertEqual(set(sub["cik"]), set(ciks))
                self.assertEqual(set(df["adsh"]), set(sub["adsh"]))

    def test_single_string_is_not_treated_as_individual_symbols(self):
        with self.assertRaises(TypeError):
            extract_submissions_and_facts(Mock(), ticker_list="MSFT")

    def test_empty_or_unmatched_list_selects_no_companies(self):
        for symbols in ([], ["unknown"]):
            with (
                self.subTest(symbols=symbols),
                patch.object(pipeline, "read_tickers", return_value=self.tickers) as read,
                patch.object(pipeline, "URLFetcher") as fetcher,
            ):
                df, sub = extract_submissions_and_facts(Mock(), ticker_list=symbols)
                self.assertTrue(df.empty and sub.empty)
                self.assertEqual(str(df["tag"].dtype), "category")
                self.assertEqual(str(sub["ticker"].dtype), "category")
                fetcher.return_value.fetch.assert_not_called()
                if not symbols:
                    read.assert_not_called()

    def test_delta_limits_new_filings_and_preserves_history(self):
        previous = self.submissions.iloc[:1].drop(columns="file").assign(ticker="msft")
        bulk_rows = self.submissions.iloc[:0].drop(columns="version")
        with (
            patch.object(pipeline, "read_tickers", return_value=self.tickers),
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "read_submissions_2", return_value=bulk_rows) as bulk,
        ):
            df, sub = extract_submissions_and_facts(
                Mock(), ticker_list=["TSLA"], prev_df=self.facts.iloc[:1], prev_sub=previous
            )

        np.testing.assert_array_equal(bulk.call_args.args[0], [3])
        self.assertEqual(df["adsh"].tolist(), [101])
        self.assertEqual(sub["ticker"].tolist(), ["msft"])


class ExtractPipelineDeltaTests(unittest.TestCase):
    def test_determine_delta_first_period_uses_two_quarter_lookback(self):
        prev_sub = pd.DataFrame(
            {
                "accepted": pd.to_datetime(
                    [
                        "2026-01-10 12:00:00",
                        "2026-05-16 08:30:00",
                        "2025-12-31 23:59:59",
                    ]
                )
            }
        )

        self.assertEqual(determine_delta_first_period(prev_sub), (2025, 4))

    def test_normalize_submission_dtypes_converts_ticker_to_category(self):
        sub = pd.DataFrame(
            {
                "cik": [1],
                "sic": [1234],
                "adsh": [1001],
                "version": [2024],
                "amendment_adsh": [0],
                "period": pd.to_datetime(["2026-03-31"]),
                "accepted": pd.to_datetime(["2026-05-16 08:30:00"]),
                "ticker": ["TEST"],
            }
        )

        normalized = normalize_submission_dtypes(sub)

        self.assertEqual(str(normalized["ticker"].dtype), "category")

    def test_delta_filters_new_submissions_to_rows_with_extracted_facts(self):
        class Logger:
            def info(self, message):
                pass

        prev_df = pd.DataFrame(
            {
                "adsh": [1001],
                "tag": ["Revenue"],
                "start": pd.to_datetime(["2025-01-01"]),
                "end": pd.to_datetime(["2025-12-31"]),
                "value": [10.0],
            }
        )
        prev_sub = pd.DataFrame(
            {
                "cik": [1],
                "sic": [1234],
                "adsh": [1001],
                "version": [2024],
                "amendment_adsh": [0],
                "is_amended": [False],
                "period": pd.to_datetime(["2025-12-31"]),
                "accepted": pd.to_datetime(["2026-05-16 08:30:00"]),
                "form": ["10-K"],
                "ticker": ["OLD"],
            }
        )
        tickers = pd.DataFrame({"cik": [1, 2], "ticker": ["OLD", "NEW"]})
        current_bulk_sub = pd.DataFrame(
            {
                "cik": [1, 2],
                "sic": [1234, 5678],
                "adsh": [2001, 2002],
                "period": pd.to_datetime(["2026-03-31", "2026-03-31"]),
                "accepted": pd.to_datetime(["2026-05-17", "2026-05-18"]),
                "form": ["10-Q", "10-Q"],
                "file": ["a.htm", "b.htm"],
            }
        )
        updated_delta_sub = current_bulk_sub.drop(columns="file").copy()
        updated_delta_sub["version"] = [2025, 0]
        delta_df = pd.DataFrame(
            {
                "adsh": [2001],
                "tag": ["Revenue"],
                "start": pd.to_datetime(["2026-01-01"]),
                "end": pd.to_datetime(["2026-03-31"]),
                "value": [20.0],
            }
        )

        with (
            patch("edgarfacts.extract.pipeline.read_tickers", return_value=tickers),
            patch("edgarfacts.extract.pipeline.read_tags", return_value=np.array(["Revenue"])),
            patch("edgarfacts.extract.pipeline.read_submissions_2", return_value=current_bulk_sub),
            patch("edgarfacts.extract.pipeline.update_version_info", return_value=updated_delta_sub),
            patch("edgarfacts.extract.pipeline.read_missing_figures", return_value=delta_df),
        ):
            df, sub = extract_submissions_and_facts_delta(
                fetcher=None,
                logger=Logger(),
                prev_df=prev_df,
                prev_sub=prev_sub,
            )

        self.assertEqual(set(df["adsh"].tolist()), {1001, 2001})
        self.assertEqual(set(sub["adsh"].tolist()), {1001, 2001})
        self.assertNotIn(2002, sub["adsh"].tolist())
        self.assertEqual(str(sub["ticker"].dtype), "category")

    def test_repair_version_keeps_zero_when_cik_has_no_known_version(self):
        sub = pd.DataFrame(
            {
                "cik": [1, 1],
                "accepted": pd.to_datetime(["2026-05-16", "2026-02-16"]),
                "adsh": [1001, 1002],
                "amendment_adsh": [0, 0],
                "version": [0, 0],
            }
        )

        repaired = repair_version(sub)

        self.assertEqual(repaired["version"].tolist(), [0, 0])
        self.assertEqual(str(repaired["version"].dtype), "int64")


if __name__ == "__main__":
    unittest.main()
