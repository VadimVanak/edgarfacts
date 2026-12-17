import logging
import unittest

import numpy as np
import pandas as pd

from edgarfacts.transforms.compute.formula_arcs import apply_formula_arcs


def rules(*rows):
    return pd.DataFrame(
        rows, columns=["version_from", "version_to", "formula", "selected_tag", "true_paths"]
    )


def figures(*rows):
    data = pd.DataFrame(rows, columns=["adsh", "tag", "start", "end", "value"])
    data["tag"] = pd.Categorical(data["tag"], ordered=True)
    data["value"] = data["value"].astype(float)
    return data.assign(is_computed=False)


class FormulaArcsTests(unittest.TestCase):
    def test_chained_rules_paths_versions_and_missing_targets(self):
        arcs = rules(
            (2020, 2021, "Final-2*Mid", "Final", "[]"),
            (2020, 2021, "2*Mid-A+B-C", "Mid", "[Mid,A,~B] | [B,C]"),
            (2020, 2021, "Disabled-A", "Disabled", ""),
            (2020, 2021, "Impossible-A", "Impossible", "[~Impossible]"),
        )
        sub = pd.DataFrame({"adsh": [1, 2, 3, 4], "version": [2019, 2020, 2021, 2022]})
        facts = figures(
            (1, "A", 1, 2, 30),
            (2, "A", 1, 2, 5),
            (2, "Mid", 1, 2, np.nan),
            (2, "A", 2, 2, 10),
            (2, "B", 2, 2, 0),
            (2, "C", 1, 3, 12),
            (3, "B", 2, 2, 4),
            (3, "C", 2, 2, 10),
            (3, "Final", 2, 2, 0),
            (4, "A", 1, 2, 20),
        )
        original = facts.copy()
        result = apply_formula_arcs(facts, sub, arcs)
        pd.testing.assert_frame_equal(facts, original)
        self.assertTrue(result["tag"].cat.ordered)
        self.assertEqual(len(result), 4)
        self.assertEqual(
            result.set_index(["adsh", "tag"])["value"].to_dict(),
            {(2, "Mid"): 2.5, (2, "Final"): 5, (3, "Mid"): 3, (3, "Final"): 0},
        )
        self.assertEqual(result.loc[~result["is_computed"], "value"].tolist(), [0])

    def test_finish_each_sequence_before_starting_the_next(self):
        arcs = rules(
            (2023, 2023, "Total-A", "Total", "[]"),
            (2023, 2023, "Total-2*Mid", "Total", "[]"),
            (2023, 2023, "Late-Low", "Late", "[]"),
            (2023, 2023, "Low-Total", "Low", "[]"),
            (2023, 2023, "Mid-A", "Mid", "[]"),
        ).assign(sequence=["2", "10", "10", "2", "10"])
        sub = pd.DataFrame({"adsh": [1], "version": [2023]})
        result = apply_formula_arcs(figures((1, "A", 1, 2, 5)), sub, arcs)
        # Total needs a second high pass. Low must never unlock Late afterward.
        self.assertEqual(
            result.set_index("tag")["value"].to_dict(), {"Mid": 5, "Total": 10, "Low": 10}
        )

    def test_progress_and_batch_equivalence(self):
        arcs = rules((2023, 2023, "Total-A", "Total", "[]"))
        sub = pd.DataFrame({"adsh": range(25), "version": 2023})
        facts = figures(*[(i, "A", 1, 2, i) for i in range(25)])
        logger = logging.getLogger(__name__)
        with self.assertLogs(logger, level="INFO") as logs:
            result = apply_formula_arcs(facts, sub, arcs, logger=logger, batch_size=1)
        self.assertIn("25/25", logs.output[-1])
        self.assertLessEqual(len(logs.output), 11)
        pd.testing.assert_frame_equal(result, apply_formula_arcs(facts, sub, arcs))

    def test_reject_ambiguous_inputs_and_invalid_rules(self):
        sub = pd.DataFrame({"adsh": [1], "version": [2023]})
        facts = figures((1, "A", 1, 2, 1))
        arcs = rules((2023, 2023, "Total-A", "Total", "[]"))
        with self.assertRaisesRegex(ValueError, "one row"):
            apply_formula_arcs(pd.concat([facts, facts]), sub, arcs)
        with self.assertRaisesRegex(ValueError, "conflicting versions"):
            apply_formula_arcs(facts, pd.concat([sub, sub.assign(version=2022)]), arcs)
        with self.assertRaisesRegex(ValueError, "Invalid formula"):
            apply_formula_arcs(facts, sub, arcs.assign(formula="Total--A"))
        with self.assertRaisesRegex(ValueError, "Unknown tag"):
            apply_formula_arcs(facts, sub, arcs.assign(true_paths="[Other]"))
