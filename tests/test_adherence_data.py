"""Dataset loaders for data that has not arrived yet: Toyota Smarthome and our footage.

Built on tiny fake folders in a temp dir (a 2-second generated video, made-up
file names). They check the schema/dry-run logic, not the real datasets.
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adherence.data import custom_footage as cf
from src.adherence.data import toyota_smarthome as ts


def write_csv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def tiny_video(path, seconds=2, fps=10):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(seconds * fps):
        out.write(np.zeros((48, 64, 3), dtype=np.uint8))
    out.release()


EVENT_OK = ["E1", "c1.mp4", "A01", "S01", "corner1", "3.5", "normal", "0.2", "1.5", "take_medicine",
            "tablet", "oral", "pill_bottle", "glass", "1", "1", "1", "none", "0", "lab1", ""]


class CustomFootageTest(unittest.TestCase):
    def make(self, root, events=None, sessions=None, doses=None):
        write_csv(root / "sessions.csv", cf.SESSION_COLUMNS, sessions or [
            ["S01", "2026-12-01", "bed", "A01", "corner1", "3.5", "2.4", "35", "normal", "train", ""],
            ["S02", "2026-12-01", "bed", "A02", "corner1", "3.5", "2.4", "35", "dim", "test", ""]])
        write_csv(root / "labels" / "events.csv", cf.EVENT_COLUMNS, events or [EVENT_OK])
        write_csv(root / "labels" / "dose_windows.csv", cf.DOSE_WINDOW_COLUMNS, doses or [
            ["c1.mp4", "m", "0", "2", "tablet", "oral", "1", "taken", ""]])
        tiny_video(root / "clips" / "S01" / "c1.mp4")

    def test_waiting_for_data(self):
        res = cf.check_dataset({"root": Path(tempfile.gettempdir()) / "no_such_sage_dir_xyz"})
        self.assertFalse(res["ok"])
        self.assertTrue(res["summary"]["waiting_for_data"])

    def test_valid_dataset_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root)
            res = cf.check_dataset({"root": root})
            self.assertEqual(res["problems"], [])
            self.assertEqual(res["summary"]["events_by_label"], {"take_medicine": 1})
            self.assertEqual(res["summary"]["test_actors"], ["A02"])

    def test_bad_rows_and_leakage_are_reported(self):
        bad = list(EVENT_OK)
        bad[9], bad[10], bad[11] = "take_pill", "", ""     # old label, no form/method
        late = list(EVENT_OK)
        late[0], late[8] = "E2", "9.0"                      # ends after the 2 s clip
        syrup_wrong = list(EVENT_OK)
        syrup_wrong[0], syrup_wrong[10], syrup_wrong[11] = "E3", "liquid", "oral"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root, events=[bad, late, syrup_wrong], sessions=[
                ["S01", "d", "bed", "A01", "c", "3", "2", "35", "normal", "train", ""],
                ["S02", "d", "bed", "A01", "c", "3", "2", "35", "normal", "test", ""]])
            text = "\n".join(cf.check_dataset({"root": root})["problems"])
        self.assertIn("label 'take_pill'", text)
        self.assertIn("past the clip end", text)
        self.assertIn("form/method", text)
        self.assertIn("both train and test", text)

    def test_wrong_columns_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root)
            write_csv(root / "labels" / "events.csv", cf.EVENT_COLUMNS[:-1] + ["note"], [EVENT_OK])
            text = "\n".join(cf.check_dataset({"root": root}, open_videos=False)["problems"])
        self.assertIn("missing columns ['notes']", text)
        self.assertIn("unexpected columns ['note']", text)

    def test_cvat_export_class_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "obj.names").write_text("pill_bottle\nblister_pack\npill_organizer\nsyrup_bottle\n")
            self.assertEqual(cf.check_container_export(d), [])
            (d / "obj.names").write_text("blister_pack\npill_bottle\n")
            self.assertEqual(len(cf.check_container_export(d)), 1)

    def test_cloud_synced_root_refused(self):
        res = cf.check_dataset({"root": Path(r"C:\Users\x\OneDrive\sage_medication")})
        self.assertIn("cloud-synced", res["problems"][0])

    def test_templates_have_the_spec_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = cf.write_templates(tmp)
            header = Path(files[1]).read_text().splitlines()[0].split(",")
            self.assertEqual(header, cf.EVENT_COLUMNS)
            for i, row in enumerate(csv.DictReader(open(files[1], encoding="utf-8"))):
                self.assertEqual(cf.check_event_row(row, i), [], row)


class ToyotaSmarthomeTest(unittest.TestCase):
    def settings(self, root, **kw):
        s = ts.load_settings()
        s.update(root=Path(root), **kw)
        return s

    def test_waiting_for_data(self):
        res = ts.inventory(self.settings(Path(tempfile.gettempdir()) / "no_such_tsh_xyz"), open_videos=0)
        self.assertTrue(res["summary"]["waiting_for_data"])

    def test_inventory_discovers_labels_and_needs_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("Drink.Fromcup_p02_r00_v05_c03.mp4", "Takepills_p03_r01_v01_c07.mp4",
                         "Eat.Snack_p04_r00_v02_c01.mp4", "Walk_p05_r00_v01_c02.mp4"):
                (root / name).write_bytes(b"")
            res = ts.inventory(self.settings(root), open_videos=0)
        s = res["summary"]
        self.assertEqual(s["parsed"], 4)
        self.assertEqual(s["relevant_labels"]["pill"], ["Takepills"])
        self.assertEqual(s["relevant_labels"]["drink"], ["Drink.Fromcup"])
        self.assertEqual(sorted(s["proposed_subject_split"]["test"] + s["proposed_subject_split"]["train"]),
                         ["p02", "p03", "p04", "p05"])
        self.assertTrue(any("label_map_verified is false" in p for p in res["problems"]))

    def test_unparsed_names_and_unknown_map_labels_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "P02T01C06.mp4").write_bytes(b"")
            res = ts.inventory(self.settings(root, label_map={"Takepills": "take_medicine"}), open_videos=0)
        text = "\n".join(res["problems"])
        self.assertIn("do not match filename_pattern", text)

    def test_cloud_synced_root_refused(self):
        res = ts.inventory(self.settings(r"C:\Users\x\Google Drive\toyota"), open_videos=0)
        self.assertFalse(res["ok"])
        self.assertIn("cloud-synced", res["problems"][0])


if __name__ == "__main__":
    unittest.main()
