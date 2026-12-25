# src/edgarfacts/__init__.py
"""
edgarfacts

A Python package for extracting SEC EDGAR XBRL company facts and
filing submissions into analysis-ready pandas DataFrames.

Public API:
- get_logger
- extract_submissions_and_facts
- check_submissions_and_facts
"""

from __future__ import annotations

# Public logging utility
from .logging_utils import get_logger

# Public extraction pipeline
from .extract.pipeline import extract_submissions_and_facts

# Public validation / emergency-break checks
from .validation.checks import check_submissions_and_facts, check_build_base_figures_selected_results, check_pivot_figures

# Public transformations
from .transforms.compute.applicability_plan import load_applicability_json
from .transforms.applicability import (
    learn_formula_applicability,
    learn_formula_applicability_v2,
    learn_formula_applicability_v2_debug,
    save_applicability_json,
)
from .transforms.figures import build_base_figures, build_base_figures_v2
from .transforms.figures_debug import build_base_figures_v2_debug

from .transforms.taxonomy.formulas import build_statement_formulas

# Pivotization
from .transforms.pivotize import transform_and_pivot_figures

__all__ = [
    "load_applicability_json",
    "learn_formula_applicability",
    "learn_formula_applicability_v2",
    "learn_formula_applicability_v2_debug",
    "save_applicability_json",
    "build_statement_formulas",
    "get_logger",
    "extract_submissions_and_facts",
    "check_submissions_and_facts",
    "check_build_base_figures_selected_results",
    "build_base_figures",
    "build_base_figures_v2",
    "build_base_figures_v2_debug",
    "transform_and_pivot_figures",
    "check_pivot_figures",
]
