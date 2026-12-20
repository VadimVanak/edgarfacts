# src/edgarfacts/extract/tickers.py
"""
Ticker ↔ CIK mapping utilities.

This module downloads and prepares the SEC-maintained mapping
between ticker symbols and Central Index Keys (CIKs).
"""

from __future__ import annotations

import csv
import logging
import re
from http.client import HTTPException
from io import BytesIO, StringIO

import numpy as np
import pandas as pd

from edgarfacts.fetching import URLFetcher


_TICKER_URL = "https://www.sec.gov/include/ticker.txt"
_ARCHIVES = "https://www.sec.gov/Archives/"
_MASTER_INDEX = _ARCHIVES + "edgar/full-index/master.idx"
_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
_SYMBOL = rb"[A-Za-z][A-Za-z0-9]{0,4}"
_TRADING_SYMBOL = re.compile(rb"dei:TradingSymbol[^<>]*>(" + _SYMBOL + rb")<")
_FILENAME_SYMBOL = re.compile(rb"<FILENAME>(" + _SYMBOL + rb")-")


def _filing_symbol(filing: bytes) -> str | None:
    """Prefer a valid inline trading symbol over the document filename."""
    match = _TRADING_SYMBOL.search(filing) or _FILENAME_SYMBOL.search(filing)
    return match.group(1).decode("ascii").lower() if match else None


def _missing_tickers(
    fetcher: URLFetcher, tickers: pd.DataFrame, logger: logging.Logger | None = None
) -> list[tuple[str, int]]:
    """Try eligible filings in master-index order until each missing CIK resolves."""
    known_ciks = set(tickers["cik"])
    known_symbols = {str(symbol).lower() for symbol in tickers["ticker"]}
    warnings = logger if logger is not None else logging.getLogger(__name__)
    try:
        with fetcher.fetch(_MASTER_INDEX) as response:
            # Only ASCII fields are needed. Company names may contain non-UTF8 bytes.
            lines = StringIO(response.read().decode("latin-1"))
    except (OSError, HTTPException) as exc:
        warnings.warning("Could not retrieve SEC master index: %s", exc)
        return []

    for line in lines:
        if re.fullmatch(r"-+", line.strip()):
            break

    candidates = []
    last_position = {}
    for row in csv.reader(lines, delimiter="|", quoting=csv.QUOTE_NONE):
        if len(row) != 5 or row[2].strip() not in _FORMS:
            continue
        cik_text, filename = row[0].strip(), row[4].strip()
        if not cik_text.isdecimal() or not filename:
            continue
        cik = int(cik_text)
        if cik in known_ciks:
            continue
        last_position[cik] = len(candidates)
        candidates.append((cik, filename))

    total = len(last_position)
    if logger is not None:
        logger.info("Found %d CIKs without known tickers", total)

    # Preserve index order even if filings for different CIKs are interleaved.
    additions = []
    completed = 0
    for position, (cik, filename) in enumerate(candidates):
        if cik in known_ciks:
            continue
        try:
            with fetcher.fetch(_ARCHIVES + filename) as response:
                symbol = _filing_symbol(response.read())
        except (OSError, HTTPException) as exc:
            warnings.warning("Could not retrieve %s: %s", filename, exc)
            symbol = None

        if symbol is not None:
            known_ciks.add(cik)
            if symbol not in known_symbols:
                additions.append((symbol, cik))
                known_symbols.add(symbol)
        elif position != last_position[cik]:
            continue

        completed += 1
        if logger is not None and completed % 10 == 0:
            logger.info("Processed %d of %d CIKs", completed, total)
    return additions


def read_tickers(
    fetcher: URLFetcher, logger: logging.Logger | None = None, sub: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Supplement ticker mappings from prior submissions or SEC ticker.txt.

    When supplied, sub provides all distinct nonmissing ticker and CIK pairs.
    The optional logger reports missing CIKs and progress every ten CIKs.

    Notes
    -----
    - Keep the first ticker.txt mapping per CIK.
    - Supplement missing CIKs from current 10-Q and 10-K filings and amendments.
    - `cik` is returned as uint32 for memory efficiency.
    - `ticker` is returned as pandas Categorical.

    Returns
    -------
    pandas.DataFrame
        Columns:
        - ticker (category)
        - cik (uint32)
    """
    if sub is None:
        with fetcher.fetch(_TICKER_URL) as resp:
            tickers = pd.read_csv(
                BytesIO(resp.read()), sep="\t", names=["ticker", "cik"]
            )
        tickers = tickers.dropna(subset=["ticker"]).drop_duplicates("cik", ignore_index=True)
    else:
        tickers = sub[["ticker", "cik"]].dropna().copy()
        tickers["cik"] = tickers["cik"].astype(np.uint32)
        tickers = tickers.drop_duplicates(ignore_index=True)

    additions = _missing_tickers(fetcher, tickers, logger)
    if additions:
        extra = pd.DataFrame(additions, columns=["ticker", "cik"])
        tickers = pd.concat([tickers, extra], ignore_index=True)

    # Enforce dtypes (must not change output structure)
    tickers["cik"] = tickers["cik"].astype(np.uint32)
    tickers["ticker"] = pd.Categorical(tickers["ticker"])

    return tickers
