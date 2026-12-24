# src/edgarfacts/transforms/__init__.py
"""
Transformations for edgarfacts.

This subpackage contains post-extraction transformations applied to the
(raw) facts and submissions dataframes produced by
`extract_submissions_and_facts`.

Design principles:
- Transformations are logically independent from extraction and validation.
- Input and output dataframe schemas are explicit and stable.
- Heavy I/O (e.g. taxonomy downloads) is isolated from pure dataframe logic.
- Functions are written to be unit-testable with small synthetic datasets.

Public API:
- build_base_figures: build period-aligned figures with automatic outlier correction.
- build_base_figures_v2: build period-aligned figures with supplied corrections.
"""

from .figures import build_base_figures, build_base_figures_v2
from .figures_debug import build_base_figures_v2_debug

__all__ = ["build_base_figures", "build_base_figures_v2", "build_base_figures_v2_debug"]
