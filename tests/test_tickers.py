import logging
from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, call

import pandas as pd

from edgarfacts.extract.tickers import _filing_symbol, read_tickers
from edgarfacts.fetching import URLFetcher


TICKERS = "https://www.sec.gov/include/ticker.txt"
ARCHIVES = "https://www.sec.gov/Archives/"
MASTER = ARCHIVES + "edgar/full-index/master.idx"
HEADER = (
    b"Description: Master Index\r\n\r\n"
    b"CIK|Company Name|Form Type|Date Filed|Filename\r\n"
    b"-------------------------\r\n"
)


class TickerTests(TestCase):
    def test_supplement_missing_companies_in_index_order(self):
        index = HEADER + (
            b"00010|Known|10-K|2026-03-01|known.txt\r\n"
            b"20|Other|8-K|2026-03-01|ignored.txt\r\n"
            b"20|Caf\xe9|10-Q|2026-03-01|edgar/data/20/a.txt\r\n"
            b"30|Three|10-K|2026-03-01|b.txt\r\n"
            b"20|Two|10-Q/A|2026-03-02|c.txt\r\n"
            b"30|Three|10-K/A|2026-03-02|skip.txt\r\n"
            b"40|Four|10-K/A|2026-03-02|d.txt\r\n"
            b"50|Five|10-K|2026-03-02|e.txt\r\n"
            b"50|Five|10-Q|2026-03-03|f.txt\r\n"
            b"60|Six|10-Q|2026-03-04|g.txt\r\n"
            b"60|Six|10-K|2026-03-05|skip-duplicate.txt\r\n"
            b"70|Seven|10-Q|2026-03-04|h.txt\r\n"
        )
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"old\t10\nalias\t10\n"), BytesIO(index),
            BytesIO(b"no symbol"),
            BytesIO(b'<FILENAME>wrong-2026.htm\n<ix:nonNumeric contextRef="c-2" '
                    b'name="dei:TradingSymbol" id="f-16">XOM</ix:nonNumeric>'),
            BytesIO(b'<ix name="dei:TradingSymbol">A.B</ix>\n<FILENAME>Ab123-2026.htm'),
            BytesIO(b"<FILENAME>Q-2026.htm"),
            OSError("unavailable"), BytesIO(b"<FILENAME>retry-1.txt"),
            BytesIO(b"<FILENAME>XoM-duplicate.txt"), BytesIO(b"<FILENAME>123-invalid.txt"),
        ]
        with self.assertLogs("edgarfacts.extract.tickers", level="WARNING"):
            result = read_tickers(fetcher)
        expected = pd.DataFrame({
            "ticker": pd.Categorical(["old", "xom", "ab123", "q", "retry", "xom"]),
            "cik": pd.Series([10, 30, 20, 40, 50, 60], dtype="uint32"),
        })
        pd.testing.assert_frame_equal(result, expected)
        files = ["edgar/data/20/a.txt", "b.txt", "c.txt", "d.txt",
                 "e.txt", "f.txt", "g.txt", "h.txt"]
        self.assertEqual(fetcher.fetch.call_args_list,
                         [call(TICKERS), call(MASTER)] + [call(ARCHIVES + f) for f in files])

    def test_reject_invalid_tickers_and_imprecise_filename_markers(self):
        for symbol in (b"", b"12A", b"ABCDEF", b"A.B", b"A_B", b"A ", b"\xc3\x89"):
            with self.subTest(symbol=symbol):
                self.assertIsNone(_filing_symbol(b'dei:TradingSymbol">' + symbol + b"<"))
                self.assertIsNone(_filing_symbol(b"<FILENAME>" + symbol + b"-doc.htm"))
        self.assertIsNone(_filing_symbol(b"<filename>abc-1\n<FILENAME>abc.htm"))

    def test_unavailable_index_preserves_primary_mapping(self):
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [BytesIO(b"old\t10\n"), OSError("index unavailable")]
        with self.assertLogs("edgarfacts.extract.tickers", level="WARNING"):
            result = read_tickers(fetcher)
        self.assertEqual(result.to_dict("records"), [{"ticker": "old", "cik": 10}])

    def test_missing_separator_does_not_trigger_filing_fetches(self):
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"old\t10\n"), BytesIO(b"header--\n20|Two|10-Q|2026-01-01|a.txt"),
        ]
        self.assertEqual(read_tickers(fetcher)["cik"].tolist(), [10])
        self.assertEqual(fetcher.fetch.call_count, 2)

    def test_sub_supplements_download_and_preserves_distinct_pairs(self):
        sub = pd.DataFrame({
            "cik": ["010", "010", "10", "20", None],
            "ticker": pd.Categorical(["a", "a", "b", None, "c"]),
        })
        original = sub.copy()
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"sec\t30\n"),
            BytesIO(HEADER + b"10|Known|10-K|2026-01-01|skip.txt\n"
                    b"20|New|10-Q|2026-01-01|new.txt\n"),
            BytesIO(b"<FILENAME>NEW-2026.htm"),
        ]
        result = read_tickers(fetcher, sub=sub)
        self.assertEqual(fetcher.fetch.call_args_list, [call(TICKERS), call(MASTER), call(ARCHIVES + "new.txt")])
        self.assertEqual(list(result.itertuples(index=False, name=None)),
                         [("sec", 30), ("a", 10), ("b", 10), ("new", 20)])
        pd.testing.assert_frame_equal(sub, original)

    def test_progress_counts_distinct_ciks_including_failed_lookups(self):
        index = HEADER + b"1|Retry|10-Q|2026-01-01|retry.txt\n"
        index += b"".join(
            f"{i}|Company|10-K|2026-01-01|{i}.txt\n".encode() for i in range(1, 22)
        )
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [BytesIO(b""), BytesIO(index)] + [BytesIO(b"") for _ in range(22)]
        with self.assertLogs("ticker-test", level="INFO") as logs:
            result = read_tickers(fetcher, logger=logging.getLogger("ticker-test"),
                                  sub=pd.DataFrame(columns=["ticker", "cik"]))
        self.assertTrue(result.empty)
        self.assertEqual([record.getMessage() for record in logs.records], [
            "Found 21 CIKs without known tickers",
            "Processed 10 of 21 CIKs",
            "Processed 20 of 21 CIKs",
            f"No ticker found for 21 CIKs: {list(range(1, 22))}",
        ])

    def test_sec_wins_only_for_matching_ciks(self):
        sub = pd.DataFrame({
            "cik": ["0010", "20", "30", "40", "50"],
            "ticker": ["stale", "SEC", "alias", "keep", "same"],
        })
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"sec\t10\nalias\t10\nsame\t50\n"),
            BytesIO(HEADER + b"20|Reassigned|10-Q|2026-01-01|new.txt\n"),
        ]
        result = read_tickers(fetcher, sub=sub)
        self.assertEqual(list(result.itertuples(index=False, name=None)),
                         [("sec", 10), ("same", 50), ("SEC", 20), ("alias", 30), ("keep", 40)])

    def test_log_new_cik_for_existing_symbol(self):
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"xom\t34088\n"),
            BytesIO(HEADER + b"2115436|New|10-Q|2026-01-01|new.txt\n"),
            BytesIO(b'<ix name="dei:TradingSymbol">XOM</ix>'),
        ]
        logger = Mock()
        result = read_tickers(fetcher, logger=logger)
        self.assertEqual(list(result.itertuples(index=False, name=None)),
                         [("xom", 34088), ("xom", 2115436)])
        logger.info.assert_any_call("Found additional CIK %d for ticker %s", 2115436, "xom")

    def test_unresolved_summary_excludes_successful_retries(self):
        fetcher = Mock(spec=URLFetcher)
        fetcher.fetch.side_effect = [
            BytesIO(b"known\t10\n"),
            BytesIO(HEADER + b"30|Three|10-Q|2026-03-01|a.txt\n"
                    b"20|Two|10-Q|2026-03-01|b.txt\n"
                    b"30|Three|10-Q/A|2026-03-02|c.txt\n"
                    b"20|Two|10-Q/A|2026-03-02|d.txt\n"
                    b"40|Four|10-K|2026-03-03|e.txt\n"),
            BytesIO(b""), BytesIO(b""), BytesIO(b"<FILENAME>abc-1.htm"),
            BytesIO(b""), OSError("unavailable"),
        ]
        logger = logging.getLogger("ticker-test")
        with self.assertLogs(logger, level="INFO") as logs:
            read_tickers(fetcher, logger=logger)
        self.assertEqual(logs.records[-1].getMessage(), "No ticker found for 2 CIKs: [20, 40]")
