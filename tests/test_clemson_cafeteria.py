"""
tests/test_clemson_cafeteria.py
===============================
Tests for src/data_processing/clemson_cafeteria.py. The label-row cases are
copied from real quirks in the downloaded gt_union.txt files (mixed case,
trailing tabs, a tab-only row in p014/c1, an empty hand/utensil/container).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.data_processing.clemson_cafeteria as mod


class ParseGtLineTest(unittest.TestCase):
    def test_normal_row(self):
        r = mod.parse_gt_line("1\t525\tright\tfork\tplate\tvegetable_stir_fry\n")
        self.assertEqual(r["bite_no"], 1)
        self.assertEqual(r["sample_index"], 525)
        self.assertEqual((r["hand"], r["utensil"], r["container"]), ("right", "fork", "plate"))
        self.assertFalse(r["is_drink"])

    def test_mixed_case_and_trailing_tabs_are_cleaned(self):
        r = mod.parse_gt_line("37\t13162\tRight \tHand\tMug\twater\t\t\t\n")
        self.assertEqual((r["hand"], r["utensil"], r["container"], r["food"]),
                         ("right", "hand", "mug", "water"))
        self.assertTrue(r["is_drink"])

    def test_glass_is_a_drink(self):
        self.assertTrue(mod.parse_gt_line("9\t1769\tleft\thand\tGlass\twater")["is_drink"])

    def test_tab_only_row_is_skipped(self):
        self.assertIsNone(mod.parse_gt_line("\t\t\t\t\t\t\n"))
        self.assertIsNone(mod.parse_gt_line("\n"))

    def test_missing_fields_are_left_empty(self):
        r = mod.parse_gt_line("4\t900\t\t\t\t")
        self.assertEqual(r["sample_index"], 900)
        self.assertEqual(r["container"], "")
        self.assertFalse(r["is_drink"])

    def test_row_without_index_is_an_error(self):
        with self.assertRaises(ValueError):
            mod.parse_gt_line("12\n")


class SplitTest(unittest.TestCase):
    def test_split_is_by_participant_and_repeatable(self):
        people = [f"p{i:03d}" for i in range(50)]
        a = mod.assign_splits(people + people, test_fraction=0.2, seed=0)
        b = mod.assign_splits(list(reversed(people)), test_fraction=0.2, seed=0)
        self.assertEqual(a, b)
        self.assertEqual(sum(v == "test" for v in a.values()), 10)

    def test_different_seed_gives_different_split(self):
        people = [f"p{i:03d}" for i in range(50)]
        self.assertNotEqual(mod.assign_splits(people, seed=0), mod.assign_splits(people, seed=1))


class BuildIndexTest(unittest.TestCase):
    def _make(self, root, participant, course, n_samples, gt_text):
        d = root / "raw" / "all-data" / participant / course
        g = root / "raw" / "all-gt-bites" / participant / course
        d.mkdir(parents=True)
        g.mkdir(parents=True)
        row = "1.6\t1.5\t2.4\t1.24\t1.24\t1.24\t800.0\n"
        (d / "20120201113500388.txt").write_text(row * n_samples)
        (g / "gt_union.txt").write_text(gt_text)

    def test_end_to_end_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root, "p001", "c1", 300,
                       "1\t15\tright\tfork\tplate\trice\n2\t150\tleft\thand\tGlass\twater\t\n\t\t\t\t\t\t\n")
            self._make(root, "p002", "c1", 100, "1\t30\tright\tspoon\tbowl\tsoup\n")
            s = mod.build_index(root, test_fraction=0.5, seed=0)

            self.assertEqual(s["courses"], 2)
            self.assertEqual(s["intakes"], 3)
            self.assertEqual(s["drinks"], 1)
            self.assertEqual(s["blank_label_rows_skipped"], 1)
            self.assertEqual(s["problems"], [])
            bites = (root / "bites.csv").read_text().splitlines()
            self.assertIn("p001,c1", bites[2])
            self.assertIn(",10.0,", bites[2])  # 150 / 15 Hz
            splits = json.loads((root / "splits.json").read_text())
            self.assertEqual(sorted(splits["train"] + splits["test"]), ["p001", "p002"])

    def test_index_past_end_of_recording_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root, "p001", "c1", 100, "1\t100\tright\tfork\tplate\trice\n")
            s = mod.build_index(root)
            self.assertEqual(len(s["problems"]), 1)


if __name__ == "__main__":
    unittest.main()
