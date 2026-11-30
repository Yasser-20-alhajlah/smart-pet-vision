"""tools/close_phase2_feedback.py: sampling, counting and decision rules (no model weights needed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import close_phase2_feedback as cf  # noqa: E402


def metadata(n=120):
    return pd.DataFrame({"image": [f"img_{i:03d}" for i in range(n)],
                         "split": ["train", "val", "test"] * (n // 3),
                         "species": ["cat", "dog"] * (n // 2), "breed": ["breed"] * n})


def records(verdicts, reasons, n_segmented=None, n_detected=None):
    n = len(verdicts)
    return pd.DataFrame({"image": [f"i{k}" for k in range(n)], "verdict": verdicts, "reasons": reasons,
                         "n_detected": n_detected or [1] * n, "n_segmented": n_segmented or [1] * n,
                         "species": ["cat"] * n, "mask_fraction": [0.4] * n, "segmentation_matched": [True] * n})


class Interval(unittest.TestCase):
    def test_known_exact_intervals(self):
        low, high = cf.clopper_pearson(0, 50)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 50), places=6)   # 0.0711
        low, high = cf.clopper_pearson(2, 50)
        self.assertAlmostEqual(low, 0.00488, places=4)
        self.assertAlmostEqual(high, 0.13714, places=4)
        self.assertEqual(cf.clopper_pearson(50, 50)[1], 1.0)

    def test_invalid_counts_refused(self):
        for k, n in ((-1, 5), (6, 5), (0, 0)):
            with self.assertRaises(ValueError):
                cf.clopper_pearson(k, n)


class Part7(unittest.TestCase):
    def test_sample_ignores_row_order_and_needs_enough_images(self):
        df = metadata()
        a = cf.part7_sample(df)
        b = cf.part7_sample(df.sample(frac=1, random_state=3))
        self.assertEqual(a.image.tolist(), b.image.tolist())
        self.assertEqual(len(a), 50)
        self.assertEqual(a.image.nunique(), 50)
        with self.assertRaises(ValueError):
            cf.part7_sample(df.head(10))

    def test_overlay_marks_body_band_and_edge(self):
        im = np.full((40, 40, 3), 100, np.uint8)
        body = np.zeros((40, 40), bool)
        body[10:30, 10:30] = True
        band = np.zeros((40, 40), bool)
        band[10:12, 10:30] = True
        out = cf.overlay(im, body, band)
        self.assertEqual(out.shape, im.shape)
        self.assertTrue((out[0, 0] == 100).all())                      # background untouched
        self.assertGreater(int(out[20, 20, 1]), int(out[20, 20, 0]))   # body core is green
        self.assertEqual(out[10, 20].tolist(), [255, 0, 0])            # outline on the body edge
        with self.assertRaises(ValueError):
            cf.overlay(im, body[:10], band)

    def _sheets(self, d):
        from PIL import Image
        df = metadata()
        (d / "images").mkdir()
        (d / "proc/masks").mkdir(parents=True)
        (d / "proc/borders").mkdir()
        mask = np.zeros((60, 80), np.uint8)
        mask[10:50, 20:60] = 255
        border = np.zeros((60, 80), np.uint8)
        border[10:12, 20:60] = 255
        for name in df.image:
            Image.fromarray(np.full((60, 80, 3), 120, np.uint8)).save(d / "images" / f"{name}.jpg")
            Image.fromarray(mask).save(d / "proc/masks" / f"{name}.png")
            Image.fromarray(border).save(d / "proc/borders" / f"{name}.png")
        return df, cf.part7_sheets(cf.part7_sample(df), d / "images", d / "proc", d / "out", population=len(df))

    def test_sheets_review_table_and_tally(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            df, record = self._sheets(d)
            self.assertEqual(record["n"], 50)
            self.assertEqual(sum(record["by_split"].values()), 50)
            self.assertEqual(len(record["sheets"]), 5)
            self.assertTrue(all((d / "out" / s).is_file() for s in record["sheets"]))
            self.assertEqual(json.loads((d / "out/part7_sample.json").read_text())["ids_sha256"], record["ids_sha256"])
            review = pd.read_csv(d / "out/part7_review.csv", dtype=str)
            self.assertEqual(len(review), 50)
            with self.assertRaises(ValueError):                  # empty verdicts are not a review
                cf.part7_tally(review, record, "A Reviewer")
            review["verdict"] = ["ok"] * 48 + ["wrong", " Wrong "]
            result = cf.part7_tally(review, record, "A Reviewer", "2026-11-30")
            self.assertEqual((result["n_checked"], result["n_wrong"], result["n_ok"]), (50, 2, 48))
            self.assertEqual(sum(v["wrong"] for v in result["by_split"].values()), 2)
            self.assertEqual(len(result["wrong_images"]), 2)
            self.assertEqual(result["how_recorded"], "review table filled by the reviewer")
            noted = cf.part7_tally(review, record, "A Reviewer", "2026-11-30", "stated by the reviewer in a message")
            self.assertEqual(noted["how_recorded"], "stated by the reviewer in a message")
            self.assertAlmostEqual(result["wrong_share_ci95_clopper_pearson"][1], 0.13714, places=4)
            json.dumps(result)
            with self.assertRaises(ValueError):                  # no anonymous review
                cf.part7_tally(review, record, "  ")
            with self.assertRaises(ValueError):                  # a different or reordered sample is refused
                cf.part7_tally(review.iloc[::-1].reset_index(drop=True), record, "A Reviewer")
            with self.assertRaises(FileExistsError):             # earlier sheets are never replaced
                cf.part7_sheets(cf.part7_sample(df), d / "images", d / "proc", d / "out", population=len(df))


class Part9(unittest.TestCase):
    def test_identical_runs_serve_the_validated_value(self):
        a = records(["ready", "refer_to_staff", "ready"], ["", "no_animal", ""])
        cmp = cf.compare_records(a, a.copy())
        self.assertEqual(cmp["images_changed_verdict"], 0)
        self.assertEqual(cf.part9_decision(cmp), "serve_validated_conf")

    def test_more_referrals_keep_the_served_value(self):
        a = records(["ready", "refer_to_staff", "ready"], ["", "no_animal", ""])
        b = records(["refer_to_staff", "refer_to_staff", "ready"], ["multiple_animals", "no_animal", ""],
                    n_segmented=[2, 1, 1])
        cmp = cf.compare_records(a, b)
        self.assertEqual((cmp["newly_referred"], cmp["newly_ready"]), (1, 0))
        self.assertEqual(cmp["newly_referred_images"], ["i0"])
        self.assertEqual(cmp["reasons_added"], {"multiple_animals": 1})
        self.assertEqual(cmp["validated"]["images_with_several_masks"], 1)
        self.assertEqual(cmp["images_with_changed_detector_or_classifier_output"], 0)
        self.assertEqual(cf.part9_decision(cmp), "keep_served_conf")

    def test_same_total_with_other_reasons_keeps_the_served_value(self):
        a = records(["refer_to_staff", "ready"], ["disagreement", ""])
        b = records(["refer_to_staff", "ready"], ["disagreement;multiple_animals", ""])
        cmp = cf.compare_records(a, b)
        self.assertEqual(cmp["images_changed_verdict"], 0)
        self.assertEqual(cmp["images_changed_reasons"], 1)
        self.assertEqual(cf.part9_decision(cmp), "keep_served_conf")

    def test_private_sets_list_no_images_and_misaligned_runs_are_refused(self):
        a = records(["ready", "ready"], ["", ""])
        b = records(["refer_to_staff", "ready"], ["multiple_animals", ""])
        self.assertNotIn("newly_referred_images", cf.compare_records(a, b, list_images=False))
        with self.assertRaises(ValueError):
            cf.compare_records(a, b.iloc[::-1].reset_index(drop=True))
        with self.assertRaises(ValueError):
            cf.compare_records(a.iloc[0:0], b.iloc[0:0])

    def test_team_breakdown_counts_by_labelled_animals(self):
        rec = records(["ready", "refer_to_staff", "ready", "refer_to_staff"], ["", "x", "", "y"])
        labels = pd.DataFrame({"image": ["i0", "i1", "i2", "i3"], "n_animals": [2, 2, 1, 1], "species": ["cat"] * 4})
        self.assertEqual(cf.team_breakdown(rec, labels),
                         {"multi_animal_photos": 2, "multi_animal_ready": 1,
                          "single_animal_photos": 2, "single_animal_referred": 1})
        with self.assertRaises(ValueError):
            cf.team_breakdown(rec, labels.head(3))

    def test_part9_runs_both_values_and_decides_on_validation_only(self):
        class FakePipeline:
            """Refers every image whose name ends in 7 once the mask confidence is lowered."""
            device = "cpu"

            def __init__(self, manifest):
                self.conf = manifest.segmenter_conf

            def analyze(self, im, with_images=False):
                extra = self.conf < 0.2 and im.filename.endswith("7.png")
                return {"verdict": "refer_to_staff" if extra else "ready",
                        "reasons": [{"code": "multiple_animals"}] if extra else [], "detections": [1],
                        "segmentation_animal_count": 2 if extra else 1, "species": "cat", "mask_fraction": 0.5,
                        "segmentation_matched": True}

        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub in ("runs/w", "val", "test", "team"):
                (d / sub).mkdir(parents=True)
            for key in ("det", "seg", "cls"):
                (d / "runs/w" / f"{key}.pt").write_bytes(b"x")
            (d / "runs/manifest.json").write_text(json.dumps({
                "detector": "runs/w/det.pt", "segmenter": "runs/w/seg.pt", "classifier": "runs/w/cls.pt",
                "classifier_kind": "finetune", "temperature": 1.0, "detector_conf": 0.4, "detector_iou": 0.5,
                "verify_threshold": 0.9, "min_mask_fraction": 0.05}))
            paths = {}
            for name, files in (("val", ["a1", "a2"]), ("test", ["b7", "b8"]), ("team", ["c7", "c9"])):
                for f in files:
                    Image.new("RGB", (8, 8)).save(d / name / f"{f}.png")
                paths[name] = sorted((d / name).glob("*.png"))
            sets = {"oxford_val": {"role": "decision", "paths": paths["val"]},
                    "oxford_test": {"role": "report_only", "paths": paths["test"]},
                    "team": {"role": "report_only", "paths": paths["team"], "private": True}}
            labels = pd.DataFrame({"image": ["c7", "c9"], "n_animals": [2, 1]})
            result = cf.part9(d / "runs/manifest.json", sets, d / "out", team_labels=labels,
                              pipeline_factory=FakePipeline)
            self.assertEqual((result["served_conf"], result["validated_conf"]), (0.25, 0.10))
            # Validation is unchanged, so the validated value is served although the other sets differ.
            self.assertEqual(result["decision"], "serve_validated_conf")
            self.assertEqual(result["sets"]["oxford_test"]["newly_referred_images"], ["b7"])
            self.assertNotIn("newly_referred_images", result["sets"]["team"])
            self.assertEqual(result["sets"]["team"]["by_labelled_animals"]["validated"]["multi_animal_ready"], 0)
            self.assertEqual(result["sets"]["team"]["by_labelled_animals"]["served"]["multi_animal_ready"], 1)
            self.assertFalse(result["sets"]["oxford_val"]["served_baseline_vs_report"]["same"])
            self.assertTrue((d / "out/part9_oxford_val_served.csv").is_file())
            json.dumps(result)                                   # JSON-ready
            with self.assertRaises(FileExistsError):
                cf.part9(d / "runs/manifest.json", sets, d / "out", pipeline_factory=FakePipeline)
            with self.assertRaises(ValueError):                  # the decision set must be validation
                cf.part9(d / "runs/manifest.json", {"oxford_test": {"role": "decision", "paths": paths["test"]}},
                         d / "out2", pipeline_factory=FakePipeline)


class Part14(unittest.TestCase):
    def test_mask_pair_stats(self):
        a = np.zeros((4, 4), bool)
        b = a.copy()
        self.assertEqual(cf.mask_pair_stats(a, b), {"iou": 1.0, "disagreement": 0.0})
        a[:2] = True
        b[1:3] = True
        s = cf.mask_pair_stats(a, b)
        self.assertAlmostEqual(s["iou"], 4 / 12)
        self.assertAlmostEqual(s["disagreement"], 8 / 16)
        with self.assertRaises(ValueError):
            cf.mask_pair_stats(a, b[:2])

    def _frame(self, iou, same, gt=True, onnx_shift=0.0):
        n = len(iou)
        df = pd.DataFrame({"image": [f"i{k}" for k in range(n)], "pt_vs_onnx_iou": iou,
                           "pt_vs_onnx_disagreement": [0.0 if v == 1 else 0.01 for v in iou],
                           "instances_pt": [1] * n, "instances_onnx": [1 if s else 2 for s in same]})
        if gt:
            df["iou_pt"], df["dice_pt"] = 0.92, 0.96
            df["iou_onnx"], df["dice_onnx"] = 0.92 - onnx_shift, 0.96 - onnx_shift
        return df

    def test_pass_rule(self):
        good = cf.part14_summary(self._frame([1.0] * 99 + [0.95], [True] * 100))
        self.assertTrue(good["passed_mask_parity"])
        self.assertEqual(good["images_with_identical_masks"], 99)
        self.assertEqual(set(good["checks"]), {"mean_mask_iou", "same_instance_count", "task_metric"})
        low_iou = cf.part14_summary(self._frame([0.97] * 100, [True] * 100))
        self.assertFalse(low_iou["passed_mask_parity"])
        self.assertFalse(low_iou["checks"]["mean_mask_iou"])
        counts = cf.part14_summary(self._frame([1.0] * 100, [True] * 97 + [False] * 3))
        self.assertFalse(counts["passed_mask_parity"])
        self.assertFalse(counts["checks"]["same_instance_count"])
        metric = cf.part14_summary(self._frame([1.0] * 100, [True] * 100, onnx_shift=0.006))
        self.assertFalse(metric["passed_mask_parity"])
        self.assertFalse(metric["checks"]["task_metric"])

    def test_no_verdict_without_ground_truth(self):
        s = cf.part14_summary(self._frame([1.0] * 10, [True] * 10, gt=False))
        self.assertIsNone(s["passed_mask_parity"])
        self.assertFalse(s["ground_truth"])
        with self.assertRaises(ValueError):
            cf.part14_summary(self._frame([], []))

    def test_reference_outputs_found_in_any_nesting(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        head, proto = torch.zeros(1, 38, 84), torch.ones(1, 32, 16, 16)
        feats = [torch.zeros(1, 64, 8, 8)]
        for nested in ((head, (feats, torch.zeros(1, 32, 84), proto)),                       # older heads
                       ((head, proto), {"feats": feats, "boxes": torch.zeros(1, 4, 84)})):   # newer heads
            got_head, got_proto = cf.reference_outputs(nested, [(1, 38, 84), (1, 32, 16, 16)])
            self.assertEqual(got_head.shape, (1, 38, 84))
            self.assertEqual(float(got_proto.max()), 1.0)
        with self.assertRaises(ValueError):
            cf.reference_outputs((head,), [(1, 2, 3)])


class Rules(unittest.TestCase):
    def test_rules_are_the_ones_fixed_before_the_run(self):
        self.assertEqual((cf.RULES["part7"]["n"], cf.RULES["part7"]["seed"]), (50, 42))
        self.assertEqual((cf.RULES["part9"]["validated_conf"], cf.RULES["part9"]["decision_set"]), (0.10, "oxford_val"))
        self.assertEqual((cf.RULES["part14"]["mean_mask_iou_min"], cf.RULES["part14"]["same_instance_count_min"],
                          cf.RULES["part14"]["task_metric_abs_diff_max"]), (0.99, 0.98, 0.005))

    def test_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = cf.write_json(Path(d) / "a" / "x.json", {"k": np.float32(1.5)})
            self.assertEqual(json.loads(path.read_text()), {"k": 1.5})
            with self.assertRaises(FileExistsError):
                cf.write_json(path, {})


if __name__ == "__main__":
    unittest.main()
