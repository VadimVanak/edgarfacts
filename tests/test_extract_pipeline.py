import unittest
from pathlib import Path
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


def source_accessions():
    source = Path(__file__).resolve().parents[1] / "docu/source/extra_sub.csv"
    return set(pd.read_csv(source, sep=";", usecols=["adsh"])["adsh"])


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
            ({"ticker_list": ["AAPL", "tsla", " BOX "]}, [2, 3], self.periods[-2:]),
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
                patch.object(pipeline, "read_missing_figures_2", return_value=facts) as fallback,
            ):
                df, sub = extract_submissions_and_facts(Mock(), **kwargs)

                np.testing.assert_array_equal(load.call_args.args[0], ciks)
                self.assertEqual(fsd.call_args.args[0], periods)
                np.testing.assert_array_equal(fsd.call_args.args[2], ciks)
                np.testing.assert_array_equal(bulk.call_args.args[0], ciks)
                extra = source_accessions() if kwargs.get("ticker_list") is None else {156459016024983}
                self.assertEqual(set(sub["adsh"]), set(df["adsh"]) | extra)
                self.assertTrue(sub["adsh"].is_unique)
                self.assertEqual(set(sub.loc[sub["adsh"].isin(df["adsh"]), "cik"]), set(ciks))
                pd.testing.assert_frame_equal(fallback.call_args.args[3], sub)

    def test_shared_ticker_full_and_delta(self):
        tickers = self.tickers.assign(ticker=["xom", "xom", "other"])
        selected = self.submissions.iloc[:2]
        facts = self.facts.iloc[:2]
        fetcher = Mock()
        fetcher.fetch.return_value = None
        with (
            patch.object(pipeline, "read_tickers", return_value=tickers),
            patch.object(pipeline, "read_periods", return_value=self.periods),
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "load_facts", return_value=facts) as load,
            patch.object(pipeline, "read_submissions_parallel", return_value=selected),
            patch.object(pipeline, "read_submissions_2", return_value=selected.drop(columns="version")) as bulk,
            patch.object(pipeline, "read_missing_figures_2", return_value=facts),
            patch.object(pipeline, "read_missing_figures", return_value=facts.iloc[1:]),
        ):
            _, full = extract_submissions_and_facts(Mock(), ticker_list=["XOM"])
            np.testing.assert_array_equal(load.call_args.args[0], [1, 2])
            previous = full.loc[full["cik"] == 1]
            _, delta = extract_submissions_and_facts_delta(
                fetcher, Mock(), facts.iloc[:1], previous, ticker_list=["XOM"]
            )
            np.testing.assert_array_equal(bulk.call_args.args[0], [1, 2])
        for sub in (full, delta):
            self.assertCountEqual(zip(sub["ticker"], sub["cik"]), [("xom", 1), ("xom", 2)])

    def test_full_deduplicates_facts_after_fallback_and_keeps_shared_accessions(self):
        submissions = self.submissions.iloc[[0, 0, 1]].assign(adsh=101)
        bulk = submissions.drop(columns="version")
        facts = self.facts.assign(adsh=101, value=[10.0, 20.0, 10.0])
        with (
            patch.object(pipeline, "read_tickers", return_value=self.tickers),
            patch.object(pipeline, "read_periods", return_value=self.periods),
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "load_facts", return_value=facts.iloc[:0]),
            patch.object(pipeline, "read_submissions_parallel", return_value=submissions),
            patch.object(pipeline, "read_submissions_2", return_value=bulk),
            patch.object(pipeline, "read_missing_figures_2", return_value=facts),
        ):
            df, sub = extract_submissions_and_facts(Mock(), ticker_list=["msft", "aapl"])

        self.assertEqual(df["value"].tolist(), [20.0, 10.0])
        self.assertCountEqual(zip(sub["adsh"], sub["cik"]), [(101, 1), (101, 1), (101, 2)])

    def test_delta_deduplicates_facts_and_keeps_shared_accessions_on_all_paths(self):
        previous = self.submissions.iloc[[0, 0, 1]].drop(columns="file").assign(
            adsh=101, ticker=["msft", "msft", "aapl"]
        )
        facts = self.facts.assign(adsh=101, value=[10.0, 20.0, 10.0])
        new = self.submissions.iloc[:2].assign(adsh=201)
        new_facts = self.facts.iloc[:2].assign(adsh=201)
        symbols = ["msft", "aapl"]
        for selected, rows, extracted in [
            ([], new, None),
            (["unknown"], new, None),
            (symbols, new.iloc[:0], None),
            (symbols, new, None),
            (symbols, new, new_facts),
        ]:
            bulk = rows.drop(columns="version")
            versioned = rows.drop(columns="file")
            with (
                self.subTest(selected=selected, rows=len(rows), has_facts=extracted is not None),
                patch.object(pipeline, "read_tickers", return_value=self.tickers),
                patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
                patch.object(pipeline, "read_submissions_2", return_value=bulk),
                patch.object(pipeline, "update_version_info", return_value=versioned),
                patch.object(pipeline, "read_missing_figures", return_value=extracted),
            ):
                df, sub = extract_submissions_and_facts(
                    Mock(), ticker_list=selected, prev_df=facts, prev_sub=previous
                )

                expected_facts = [(101, 20.0), (101, 10.0)]
                expected_sub = [(101, 1), (101, 1), (101, 2)]
                if extracted is not None:
                    expected_facts.append((201, 10.0))
                    expected_sub.extend([(201, 1), (201, 2)])
                self.assertEqual(list(zip(df["adsh"], df["value"])), expected_facts)
                self.assertCountEqual(zip(sub["adsh"], sub["cik"]), expected_sub)

    def test_supplemental_rows_keep_submission_schema_and_verified_filer(self):
        with (
            patch.object(pipeline, "read_tickers", return_value=self.tickers),
            patch.object(pipeline, "read_missing_figures_2", return_value=self.facts.iloc[:0]),
        ):
            _, sub = extract_submissions_and_facts(Mock(), ticker_list=["BOX"])

        self.assertEqual(sub.columns.tolist(), [
            "adsh", "cik", "sic", "form", "period", "accepted", "version",
            "amendment_adsh", "is_amended", "ticker",
        ])
        self.assertEqual(sub.dtypes.astype(str).tolist(), [
            "int64", "int64", "int64", "object", "datetime64[s]", "datetime64[s]",
            "int64", "int64", "bool", "category",
        ])
        self.assertEqual(sub["ticker"].tolist(), ["box"])
        self.assertEqual(sub.iloc[0]["cik"], 1372612)
        self.assertEqual(sub.iloc[0]["accepted"], pd.Timestamp("2016-09-07 16:11:58"))

    def test_delta_adds_historical_filings_once_even_without_new_bulk_rows(self):
        previous = self.submissions.iloc[:1].drop(columns="file").assign(
            ticker="wfc", cik=72971, period=pd.Timestamp("2023-06-30"),
            accepted=pd.Timestamp("2023-08-01"), version=2022,
        )
        tickers = pd.DataFrame({"cik": [72971], "ticker": ["wfc"]})
        with (
            patch.object(pipeline, "read_tickers", return_value=tickers),
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "read_submissions_2", return_value=self.submissions.iloc[:0]),
        ):
            facts, sub = extract_submissions_and_facts(
                Mock(), ticker_list=["WFC"], prev_df=self.facts.iloc[:1], prev_sub=previous
            )
            self.assertEqual(set(sub["adsh"]), {101, 7297123000142})
            self.assertEqual(sub.loc[sub["adsh"] == 101, "amendment_adsh"].item(), 7297123000142)
            sub.loc[sub["adsh"] == 7297123000142, "sic"] = 1234
            _, repeated = extract_submissions_and_facts(
                Mock(), ticker_list=["wfc"], prev_df=facts, prev_sub=sub
            )
        pd.testing.assert_frame_equal(repeated, sub)
        self.assertEqual(facts["adsh"].tolist(), [101])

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

    def test_delta_includes_old_period_amendments_accepted_since_cutoff(self):
        previous = self.submissions.iloc[:1].drop(columns="file").assign(ticker="msft")
        # The previous acceptance in May 2025 puts the cutoff at October 1, 2024.
        bulk = self.submissions.drop(columns="version").assign(
            adsh=[201, 202, 203],
            form="10-Q/A",
            period=pd.Timestamp("2020-03-31"),
            accepted=pd.to_datetime(
                ["2024-09-30 23:59:59", "2024-10-01 00:00:00", "2025-05-02 12:00:00"]
            ),
        )
        amendment_facts = self.facts.iloc[1:].assign(
            adsh=[202, 203], start=pd.Timestamp("2020-01-01"), end=pd.Timestamp("2020-03-31")
        )
        fetcher = Mock()
        fetcher.fetch.return_value = None
        with (
            patch.object(pipeline, "read_tickers", return_value=self.tickers),
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "read_submissions_2", return_value=bulk),
            patch.object(pipeline, "read_missing_figures", return_value=amendment_facts) as extract,
        ):
            _, sub = extract_submissions_and_facts_delta(
                fetcher, Mock(), self.facts.iloc[:1], previous, ticker_list=["msft", "aapl", "tsla"]
            )

        extract.assert_called_once()
        self.assertEqual(set(extract.call_args.kwargs["sub"]["adsh"]), {202, 203})
        self.assertEqual(set(sub["adsh"]), {101, 202, 203})

    def test_delta_limits_new_filings_and_preserves_history(self):
        previous = self.submissions.iloc[:1].drop(columns="file").assign(ticker="msft")
        bulk_rows = self.submissions.iloc[:0].drop(columns="version")
        logger = Mock()
        with (
            patch.object(pipeline, "read_tickers", return_value=self.tickers) as read,
            patch.object(pipeline, "read_tags", return_value=np.array(["Revenue"])),
            patch.object(pipeline, "read_submissions_2", return_value=bulk_rows) as bulk,
        ):
            df, sub = extract_submissions_and_facts(
                logger, ticker_list=["TSLA"], prev_df=self.facts.iloc[:1], prev_sub=previous
            )

        self.assertIs(read.call_args.kwargs["logger"], logger)
        pd.testing.assert_frame_equal(read.call_args.kwargs["sub"], previous)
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
        self.assertEqual(set(sub["adsh"]), {1001, 2001} | source_accessions())
        self.assertTrue(sub["adsh"].is_unique)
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
