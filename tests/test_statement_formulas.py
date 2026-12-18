from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from edgarfacts import build_statement_formulas


class TestStatementFormulas(TestCase):
    @patch("edgarfacts.transforms.taxonomy.formulas.read_taxonomy_arcs_many")
    def test_statement_formulas(self, read_arcs):
        read_arcs.return_value = pd.DataFrame(
            [
                (2009, "IS", 1, "Revenues", "Component", 1),
                (2011, "IS", 1, "Component", "Revenues", 1),
                (2011, "IS", 2, "Component", "Detail", -1),
                (2011, "IS", 3, "Other", "Unrelated", 1),
                (2013, "IS", 1, "Revenues", "Component", 1),
            ],
            columns=["version", "statement", "seq", "from", "to", "weight"],
        )

        relevant_tags, tag_depths, formula_ranges = build_statement_formulas()

        read_arcs.assert_called_once_with([2008, 2009, *range(2011, 2026)])
        np.testing.assert_array_equal(relevant_tags[:2], ["Revenues", "CostOfRevenue"])
        assert list(relevant_tags).count("AmortizationOfIntangibleAssets") == 2
        assert tag_depths["OperatingExpenses"] == 1
        assert tag_depths["SellingGeneralAndAdministrativeExpense"] == 2
        assert tag_depths["GeneralAndAdministrativeExpense"] == 3
        assert tag_depths["AmortizationOfIntangibleAssets"] == 7
        assert tag_depths["Component"] == tag_depths["Detail"] == 2
        pd.testing.assert_frame_equal(
            formula_ranges,
            pd.DataFrame(
                [
                    (2009, 2011, "Component-Revenues"),
                    (2011, 2011, "Component+Detail"),
                    (2013, 2013, "Component-Revenues"),
                ],
                columns=["version_from", "version_to", "formula"],
            ),
        )
