#!/usr/bin/env python3
"""Evidence for the three Phase 2 deductions in the instructor's feedback of 30 November 2026.

Part 7  (ground-truth masks):     a counted visual check of 50 trimap body masks.
Part 9  (thresholds):             the full pipeline at the validated mask confidence (0.10) against the
                                  served one (0.25); the validated value is served only if referrals stay the same.
Part 14 (ONNX export and parity): YOLO11s-seg exported to ONNX and compared with PyTorch at mask level.

Nothing here trains, tunes a threshold, edits a manifest or replaces an earlier evidence file: every command
writes new files into ``--out`` and refuses to overwrite. The rules in ``RULES`` were written on 30 November
2026, before the first run, and are stored with every result.

Evaluation is FP32 on purpose (no AMP): mixed precision would change the numbers that parity compares.

  python tools/close_phase2_feedback.py part7-sheets --metadata M.csv --image-dir IMG --processed PROC --out OUT
  python tools/close_phase2_feedback.py part7-tally  --review OUT/part7_review.csv --sample OUT/part7_sample.json \
                                                     --reviewer "Full Name" --out OUT
  python tools/close_phase2_feedback.py part9  --manifest runs/manifest.json --metadata M.csv --image-dir IMG \
                                               [--team-images DIR --team-labels labels.csv] --out OUT
  python tools/close_phase2_feedback.py part14 --seg-weights best.pt --manifest runs/manifest.json \
                                               --metadata M.csv --image-dir IMG --processed PROC --out OUT
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

PHASE2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PHASE2 / "src"))
sys.path.insert(0, str(PHASE2 / "tools"))

RULES = {
    "fixed_on": "2026-11-30, before the first run",
    "part7": {
        "n": 50, "seed": 42,
        "population": "all cleaned images of split v1 (train, validation and test)",
        "wrong_if": "the body mask (trimap foreground plus border band) misses a clear part of the animal, covers a "
                    "clear non-animal region, or marks another object; differences inside the border band are not errors",
    },
    "part9": {
        "validated_conf": 0.10,
        "decision_set": "oxford_val",
        "serve_validated_if": "on the validation split the number of referred images and every per-reason count are "
                              "the same at both confidences; otherwise the served value stays",
        "report_only": "the Oxford test split and the team photos are run at both values and reported; they do not "
                       "enter the decision",
    },
    "part14": {
        "mean_mask_iou_min": 0.99, "same_instance_count_min": 0.98, "task_metric_abs_diff_max": 0.005,
        "raw_tensor_difference": "reported, not a pass condition; the detector criterion A9b is unchanged",
    },
}
# Baseline values already in the report, used only to confirm that a run reproduces the delivered behaviour.
REFERENCE = {
    "oxford_val": {"source": "P2_gap_experiments_20261102.json (T4, code 879b0e8)", "referred": 35, "unmatched": 7},
    "team": {"source": "P2_supplementary_D_multi_animal_review_20261106.json (T4)", "referred": 80,
             "multi_animal_ready": 17, "single_animal_referred": 45},
    "oxford_test_masks": {"source": "M5_yolo_seg_test_metrics.json", "mIoU": 0.923, "mean_dice": 0.959},
}


# ------------------------------------------------------------------ shared
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_path(path: Path) -> Path:
    """Earlier results are never replaced."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}; choose a new output folder.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, obj: dict) -> Path:
    path = new_path(path)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return path


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(str(i) for i in ids).encode("utf-8")).hexdigest()


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval for k events in n trials."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("Need 0 <= k <= n and n >= 1.")

    def cdf(x: int, p: float) -> float:
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))

    def root(f) -> float:  # f is positive while p is too small
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else root(lambda p: alpha / 2 - (1 - cdf(k - 1, p)))
    upper = 1.0 if k == n else root(lambda p: cdf(k, p) - alpha / 2)
    return lower, upper


def split_frame(metadata: Path, split: str | None) -> pd.DataFrame:
    df = pd.read_csv(metadata)
    need = {"image", "split", "species", "breed"}
    if not need.issubset(df.columns):
        raise ValueError(f"{metadata} needs the columns {sorted(need)}.")
    if df.image.duplicated().any():
        raise ValueError("Duplicate image identifiers in the metadata.")
    if split is not None:
        df = df[df.split == split]
        if df.empty:
            raise ValueError(f"No images in split {split!r}.")
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ Part 7
def part7_sample(df: pd.DataFrame, n: int = RULES["part7"]["n"], seed: int = RULES["part7"]["seed"]) -> pd.DataFrame:
    """Simple random sample that does not depend on the row order of the metadata file."""
    if len(df) < n:
        raise ValueError(f"Cannot draw {n} images from {len(df)}.")
    cols = ["image", "split", "species", "breed"]
    return df.sort_values("image").sample(n=n, random_state=seed).reset_index(drop=True)[cols]


def overlay(image: np.ndarray, body: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Body mask in green, ambiguous border band in yellow, outline of the body mask in red."""
    im = np.asarray(image, dtype=np.float32)
    body, band = np.asarray(body, dtype=bool), np.asarray(band, dtype=bool)
    if im.ndim != 3 or im.shape[2] != 3 or im.shape[:2] != body.shape or band.shape != body.shape:
        raise ValueError("Image, body mask and border band must share height and width.")
    out = im.copy()
    core = body & ~band
    out[core] = 0.7 * im[core] + 0.3 * np.array([0, 200, 0], np.float32)
    out[band] = 0.5 * im[band] + 0.5 * np.array([255, 220, 0], np.float32)
    p = np.pad(body, 1)
    edge = body & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    for _ in range(max(1, round(max(body.shape) / 360))):  # keep the outline visible after down-scaling
        q = np.pad(edge, 1)
        edge = edge | q[:-2, 1:-1] | q[2:, 1:-1] | q[1:-1, :-2] | q[1:-1, 2:]
    out[edge] = [255, 0, 0]
    return out.astype(np.uint8)


def part7_sheets(sample: pd.DataFrame, image_dir: Path, processed: Path, out: Path, population: int,
                 tile: int = 360, cols: int = 5, per_sheet: int = 10) -> dict:
    """Review sheets, an empty review table and the record of the sample."""
    from PIL import Image, ImageDraw, ImageFont
    from spv.segment import load_gt

    try:
        font = ImageFont.load_default(size=15)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    out = Path(out)
    rows, sheets = [], []
    for start in range(0, len(sample), per_sheet):
        chunk = sample.iloc[start:start + per_sheet]
        name = f"part7_sheet_{start // per_sheet + 1}.jpg"
        sheet = Image.new("RGB", (cols * tile, -(-len(chunk) // cols) * (tile + 24)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk.itertuples()):
            with Image.open(Path(image_dir) / f"{r.image}.jpg") as f:
                im = np.asarray(f.convert("RGB"))
            body, band = load_gt(Path(processed), r.image)
            t = Image.fromarray(overlay(im, body, band))
            t.thumbnail((tile, tile))
            x, y = (i % cols) * tile, (i // cols) * (tile + 24)
            sheet.paste(t, (x, y))
            draw.text((x + 4, y + tile + 3), f"#{start + i + 1}  {r.breed[:22]} ({r.split})", fill="black", font=font)
            rows.append({"id": start + i + 1, "sheet": name, "image": r.image, "split": r.split,
                         "species": r.species, "breed": r.breed, "verdict": "", "note": ""})
        sheet.save(new_path(out / name), quality=90)
        sheets.append(name)
    pd.DataFrame(rows).to_csv(new_path(out / "part7_review.csv"), index=False)
    record = {"part": 7, "created_utc": utc_now(), "rule": RULES["part7"], "population": int(population),
              "n": int(len(sample)), "by_split": {k: int(v) for k, v in sample.split.value_counts().items()},
              "images": sample.image.tolist(), "ids_sha256": ids_sha256(sample.image), "sheets": sheets,
              "legend": "green = trimap foreground, yellow = ambiguous border band, red line = edge of the body mask"}
    write_json(out / "part7_sample.json", record)
    return record


def part7_tally(review: pd.DataFrame, sample_record: dict, reviewer: str, review_date: str | None = None,
                record_note: str | None = None) -> dict:
    """Count of wrong masks from a completed review table. The reviewer is a named person."""
    if not reviewer or not reviewer.strip():
        raise ValueError("A named reviewer is required.")
    review = review.fillna("")
    if list(review.image) != list(sample_record["images"]) or ids_sha256(review.image) != sample_record["ids_sha256"]:
        raise ValueError("The review table does not list the recorded sample in its original order.")
    verdict = review.verdict.astype(str).str.strip().str.lower()
    if not verdict.isin(["ok", "wrong"]).all():
        raise ValueError("Every row needs the verdict ok or wrong.")
    n, wrong = int(len(review)), review[verdict == "wrong"]
    low, high = clopper_pearson(len(wrong), n)
    by_split = {s: {"checked": int((review.split == s).sum()), "wrong": int((wrong.split == s).sum())}
                for s in sorted(review.split.unique())}
    return {"part": 7, "reviewer": reviewer.strip(), "review_date": review_date or utc_now()[:10],
            "recorded_utc": utc_now(), "how_recorded": record_note or "review table filled by the reviewer",
            "rule": sample_record["rule"], "population": sample_record["population"],
            "ids_sha256": sample_record["ids_sha256"], "n_checked": n, "n_wrong": int(len(wrong)),
            "n_ok": n - int(len(wrong)), "wrong_share": len(wrong) / n,
            "wrong_share_ci95_clopper_pearson": [low, high], "by_split": by_split,
            "wrong_images": wrong[["id", "image", "split", "breed", "note"]].to_dict("records"),
            "scope": "visual check of a random sample by one person; an estimate, not a check of every mask"}


# ------------------------------------------------------------------ Part 9
def pipeline_records(pipe, image_paths: list, warmup: int = 3) -> pd.DataFrame:
    """Verdict, reasons and instance counts of the pipeline for each image, as the service computes them."""
    from PIL import Image

    def analyze(path):
        with Image.open(path) as im:
            return pipe.analyze(im, with_images=False)

    for p in list(image_paths)[:warmup]:
        analyze(p)
    rows = []
    for p in image_paths:
        r = analyze(p)
        rows.append({"image": Path(p).stem, "verdict": r["verdict"],
                     "reasons": ";".join(x["code"] for x in r["reasons"]),
                     "n_detected": len(r["detections"]), "n_segmented": r.get("segmentation_animal_count"),
                     "species": r["species"], "mask_fraction": r["mask_fraction"],
                     "segmentation_matched": r["segmentation_matched"]})
    return pd.DataFrame(rows)


def referral_summary(records: pd.DataFrame) -> dict:
    """Same counts as tools/phase2_gap_experiments.referral_summary, plus images with several masks."""
    reasons = records.reasons.fillna("").str.split(";").explode()
    reasons = reasons[reasons != ""]
    return {"n": int(len(records)), "referred": int((records.verdict != "ready").sum()),
            "reason_counts": {k: int(v) for k, v in sorted(reasons.value_counts().items())},
            "unmatched": int((~records.segmentation_matched.astype(bool)).sum()),
            "images_with_several_masks": int((pd.to_numeric(records.n_segmented, errors="coerce").fillna(0) > 1).sum())}


def compare_records(served: pd.DataFrame, validated: pd.DataFrame, list_images: bool = True) -> dict:
    """Image-by-image comparison of two runs over the same images."""
    if len(served) == 0 or list(served.image) != list(validated.image):
        raise ValueError("The two runs must cover the same images in the same order.")
    s_ref, v_ref = (served.verdict != "ready").to_numpy(), (validated.verdict != "ready").to_numpy()
    as_sets = lambda col: [set(filter(None, str(x).split(";"))) for x in col.fillna("")]  # noqa: E731
    s_sets, v_sets = as_sets(served.reasons), as_sets(validated.reasons)
    added, removed = Counter(), Counter()
    for a, b in zip(s_sets, v_sets):
        added.update(b - a)
        removed.update(a - b)
    upstream = (served.n_detected.to_numpy() != validated.n_detected.to_numpy()) | \
               (served.species.to_numpy() != validated.species.to_numpy())
    out = {"served": referral_summary(served), "validated": referral_summary(validated),
           "images_changed_verdict": int((s_ref != v_ref).sum()),
           "newly_referred": int((~s_ref & v_ref).sum()), "newly_ready": int((s_ref & ~v_ref).sum()),
           "images_changed_reasons": int(sum(a != b for a, b in zip(s_sets, v_sets))),
           "reasons_added": dict(sorted(added.items())), "reasons_removed": dict(sorted(removed.items())),
           "images_with_changed_detector_or_classifier_output": int(upstream.sum())}
    if list_images:
        out["newly_referred_images"] = served.image[~s_ref & v_ref].tolist()
        out["newly_ready_images"] = served.image[s_ref & ~v_ref].tolist()
    return out


def part9_decision(comparison: dict) -> str:
    """RULES['part9']['serve_validated_if'] applied to the decision set."""
    same = (comparison["served"]["referred"] == comparison["validated"]["referred"]
            and comparison["served"]["reason_counts"] == comparison["validated"]["reason_counts"])
    return "serve_validated_conf" if same else "keep_served_conf"


def team_breakdown(records: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Referrals split by the labelled number of animals (aggregate counts only)."""
    if not {"image", "n_animals"}.issubset(labels.columns):
        raise ValueError("Team labels need the columns image and n_animals.")
    lab = labels[["image", "n_animals"]].copy()
    lab["image"] = lab.image.astype(str)
    df = records.merge(lab, on="image", how="left", validate="one_to_one")
    if df.n_animals.isna().any():
        raise ValueError("Team labels do not cover every image.")
    multi, ready = df.n_animals.astype(int) > 1, df.verdict == "ready"
    return {"multi_animal_photos": int(multi.sum()), "multi_animal_ready": int((multi & ready).sum()),
            "single_animal_photos": int((~multi).sum()), "single_animal_referred": int((~multi & ~ready).sum())}


def part9(manifest: Path, sets: dict, out: Path, validated_conf: float = RULES["part9"]["validated_conf"],
          team_labels: pd.DataFrame | None = None, pipeline_factory=None) -> dict:
    """Run every set at the served and at the validated mask confidence; decide on the decision set only.

    ``sets`` maps a name to {"role": "decision" | "report_only", "paths": [...], "private": bool}.
    """
    from spv.pipeline import Manifest

    roles = [s["role"] for s in sets.values()]
    if roles.count("decision") != 1 or RULES["part9"]["decision_set"] not in sets \
            or sets[RULES["part9"]["decision_set"]]["role"] != "decision":
        raise ValueError("Exactly one decision set is required and it must be the validation split.")
    m = Manifest.load(manifest)
    if abs(m.segmenter_conf - validated_conf) < 1e-12:
        raise ValueError("The manifest already serves the validated confidence; nothing to compare.")
    if pipeline_factory is None:
        from spv.pipeline import PetPipeline
        pipeline_factory = PetPipeline
    out = Path(out)
    records: dict = {name: {} for name in sets}
    device = None
    for tag, conf in (("served", m.segmenter_conf), ("validated", validated_conf)):
        pipe = pipeline_factory(dataclasses.replace(m, segmenter_conf=conf))
        device = str(getattr(pipe, "device", "unknown"))
        for name, spec in sets.items():
            rec = pipeline_records(pipe, spec["paths"])
            rec.to_csv(new_path(out / f"part9_{name}_{tag}.csv"), index=False)
            records[name][tag] = rec
        del pipe
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    result = {"part": 9, "executed_utc": utc_now(), "rule": RULES["part9"], "rules_fixed_on": RULES["fixed_on"],
              "served_conf": m.segmenter_conf, "validated_conf": validated_conf,
              "other_served_settings": {k: getattr(m, k) for k in ("detector_conf", "detector_iou", "segmenter_iou",
                                                                   "mask_match_iou", "min_mask_fraction",
                                                                   "verify_threshold", "imgsz", "review_mode")},
              "device": device, "sets": {}}
    for name, spec in sets.items():
        cmp = compare_records(records[name]["served"], records[name]["validated"],
                              list_images=not spec.get("private", False))
        entry = {"role": spec["role"], "n": len(spec["paths"]), **cmp}
        if name == "team" and team_labels is not None:
            entry["by_labelled_animals"] = {tag: team_breakdown(records[name][tag], team_labels)
                                            for tag in ("served", "validated")}
        if name in REFERENCE:
            ref = REFERENCE[name]
            got = {"referred": cmp["served"]["referred"], "unmatched": cmp["served"]["unmatched"]}
            if "by_labelled_animals" in entry:
                got.update({k: entry["by_labelled_animals"]["served"][k]
                            for k in ("multi_animal_ready", "single_animal_referred")})
            entry["served_baseline_vs_report"] = {
                "reference": ref, "this_run": {k: got[k] for k in ref if k in got},
                "same": all(got[k] == ref[k] for k in ref if k in got)}
        result["sets"][name] = entry
    result["decision"] = part9_decision(result["sets"][RULES["part9"]["decision_set"]])
    return result


# ----------------------------------------------------------------- Part 14
def mask_pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Masks must be aligned 2D arrays.")
    union = np.logical_or(a, b).sum()
    return {"iou": float(np.logical_and(a, b).sum() / union) if union else 1.0,
            "disagreement": float(np.logical_xor(a, b).mean())}


def union_and_count(result, height: int, width: int) -> tuple[np.ndarray, int]:
    """Union of the instance masks at the original resolution and the number of instances."""
    mask = np.zeros((height, width), dtype=bool)
    count = 0 if result.boxes is None else int(len(result.boxes))
    if result.masks is not None:
        data = result.masks.data.cpu().numpy().astype(bool)
        if data.ndim != 3 or data.shape[1:] != (height, width):
            raise ValueError(f"Masks are not at the original resolution: {data.shape} vs {(height, width)}.")
        mask = data.any(0)
    return mask, count


def _tensors(obj):
    import torch

    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def reference_outputs(ref, shapes: list) -> list:
    """The first PyTorch tensor of each requested shape, wherever the head nests it."""
    found = []
    for shape in shapes:
        hit = next((t for t in _tensors(ref) if tuple(t.shape) == tuple(shape)), None)
        if hit is None:
            raise ValueError(f"No PyTorch output of shape {tuple(shape)}; got {[tuple(t.shape) for t in _tensors(ref)]}.")
        found.append(hit.detach().cpu().numpy())
    return found


def seg_raw_parity(weights: Path, onnx_path: Path, imgsz: int, n: int = 4, seed: int = 0) -> dict:
    """Largest absolute difference of the raw outputs for the same random inputs (CPU, FP32)."""
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    net = YOLO(str(weights), task="segment").model.float().cpu().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    torch.manual_seed(seed)
    worst = dict.fromkeys(("head", "boxes_px", "class_scores", "mask_coefficients", "prototypes"), 0.0)
    shapes = None
    for _ in range(n):
        x = torch.rand(1, 3, imgsz, imgsz)
        with torch.no_grad():
            ref = net(x)
        outs = sess.run(None, {name: x.numpy()})
        if len(outs) != 2 or sorted(o.ndim for o in outs) != [3, 4]:
            raise ValueError(f"Unexpected ONNX outputs: {[o.shape for o in outs]}.")
        head, proto = sorted(outs, key=lambda o: o.ndim)
        ref_head, ref_proto = reference_outputs(ref, [head.shape, proto.shape])
        nm = proto.shape[1]
        nc = head.shape[1] - 4 - nm
        if nc < 1:
            raise ValueError(f"Cannot split the head of shape {head.shape} with {nm} mask coefficients.")
        d = np.abs(head - ref_head)
        for key, value in (("head", d.max()), ("boxes_px", d[:, :4].max()), ("class_scores", d[:, 4:4 + nc].max()),
                           ("mask_coefficients", d[:, 4 + nc:].max()), ("prototypes", np.abs(proto - ref_proto).max())):
            worst[key] = max(worst[key], float(value))
        shapes = {"head": list(head.shape), "prototypes": list(proto.shape), "classes": int(nc)}
    return {"max_abs_diff": worst, "inputs": n, "seed": seed, "imgsz": imgsz, "output_shapes": shapes,
            "providers": sess.get_providers(), "torch_threads": torch.get_num_threads()}


def compare_backends(weights: Path, onnx_path: Path, items: list, imgsz: int, conf: float, iou: float,
                     gt_loader=None) -> pd.DataFrame:
    """Final masks of PyTorch and ONNX Runtime for the same image and the same call as the service."""
    from PIL import Image, ImageOps
    from spv.segment import mask_metrics
    from ultralytics import YOLO

    pt, ox = YOLO(str(weights), task="segment"), YOLO(str(onnx_path), task="segment")
    # rect=False gives both backends the same square letterboxed input, as spv.pipeline does.
    kw = dict(imgsz=imgsz, conf=conf, iou=iou, retina_masks=True, rect=False, device="cpu", verbose=False)
    rows = []
    for name, path in items:
        with Image.open(path) as f:
            im = ImageOps.exif_transpose(f).convert("RGB")
        h, w = im.height, im.width
        mask_pt, n_pt = union_and_count(pt.predict(im, **kw)[0], h, w)
        mask_ox, n_ox = union_and_count(ox.predict(im, **kw)[0], h, w)
        pair = mask_pair_stats(mask_pt, mask_ox)
        row = {"image": name, "pt_vs_onnx_iou": pair["iou"], "pt_vs_onnx_disagreement": pair["disagreement"],
               "instances_pt": n_pt, "instances_onnx": n_ox}
        if gt_loader is not None:
            gt = np.asarray(gt_loader(name), dtype=bool)
            for tag, mask in (("pt", mask_pt), ("onnx", mask_ox)):
                score = mask_metrics(mask, gt)
                row[f"iou_{tag}"], row[f"dice_{tag}"] = score["iou"], score["dice"]
        rows.append(row)
    return pd.DataFrame(rows)


def part14_summary(per_image: pd.DataFrame, rule: dict = RULES["part14"]) -> dict:
    """Aggregates and the pass rule fixed before the run."""
    if per_image.empty:
        raise ValueError("No images were compared.")
    s = {"n_images": int(len(per_image)),
         "mean_mask_iou_pt_vs_onnx": float(per_image.pt_vs_onnx_iou.mean()),
         "min_mask_iou_pt_vs_onnx": float(per_image.pt_vs_onnx_iou.min()),
         "images_with_identical_masks": int((per_image.pt_vs_onnx_disagreement == 0).sum()),
         "max_pixel_disagreement_share": float(per_image.pt_vs_onnx_disagreement.max()),
         "same_instance_count_share": float((per_image.instances_pt == per_image.instances_onnx).mean()),
         "ground_truth": "iou_pt" in per_image}
    checks = {"mean_mask_iou": s["mean_mask_iou_pt_vs_onnx"] >= rule["mean_mask_iou_min"],
              "same_instance_count": s["same_instance_count_share"] >= rule["same_instance_count_min"]}
    if s["ground_truth"]:
        s.update(mIoU_pt=float(per_image.iou_pt.mean()), mIoU_onnx=float(per_image.iou_onnx.mean()),
                 mean_dice_pt=float(per_image.dice_pt.mean()), mean_dice_onnx=float(per_image.dice_onnx.mean()))
        tol = rule["task_metric_abs_diff_max"]
        checks["task_metric"] = (abs(s["mIoU_onnx"] - s["mIoU_pt"]) <= tol
                                 and abs(s["mean_dice_onnx"] - s["mean_dice_pt"]) <= tol)
    s["checks"] = {k: bool(v) for k, v in checks.items()}
    # Without ground truth the task-metric check is missing, so no verdict is given.
    s["passed_mask_parity"] = bool(all(checks.values())) if s["ground_truth"] else None
    return s


def part14(seg_weights: Path, out: Path, items: list, imgsz: int, conf: float, iou: float, gt_loader=None,
           cohort: str = "") -> dict:
    from spv.deploy import export_yolo_onnx
    from spv.provenance import file_sha256

    out = Path(out)
    weights_sha = file_sha256(seg_weights)
    onnx_path = export_yolo_onnx(seg_weights, imgsz, new_path(out / f"yolo11s_seg_{weights_sha[:12]}.onnx"))
    raw = seg_raw_parity(seg_weights, onnx_path, imgsz)
    per_image = compare_backends(seg_weights, onnx_path, items, imgsz, conf, iou, gt_loader)
    per_image.to_csv(new_path(out / "part14_per_image.csv"), index=False)
    lowest = per_image.sort_values("pt_vs_onnx_iou").head(10)
    return {"part": 14, "executed_utc": utc_now(), "rule": RULES["part14"], "rules_fixed_on": RULES["fixed_on"],
            "model": "YOLO11s-seg (delivered checkpoint)", "seg_weights_sha256": weights_sha,
            "onnx_file": onnx_path.name, "onnx_sha256": file_sha256(onnx_path),
            "export": {"opset": 17, "simplify": False, "dynamic": False, "precision": "FP32",
                       "input": [1, 3, imgsz, imgsz]},
            "mask_comparison": {"cohort": cohort, "conf": conf, "nms_iou": iou, "retina_masks": True,
                                "same_square_letterboxed_input": True, "device": "cpu",
                                **part14_summary(per_image)},
            "lowest_mask_iou_images": lowest[["image", "pt_vs_onnx_iou", "instances_pt", "instances_onnx"]]
            .to_dict("records"),
            "raw_output_difference": raw,
            "note": "Mask-level parity of the segmenter only. The detector criterion A9b (raw difference <= 0.001) "
                    "stays not met and is not relaxed; the service keeps running the PyTorch models."}


# --------------------------------------------------------------------- CLI
def _provenance(extra: dict) -> dict:
    from spv.provenance import record

    return record(PHASE2, extra=extra)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def cmd_part7_sheets(a) -> int:
    df = split_frame(a.metadata, None)
    record = part7_sheets(part7_sample(df), a.image_dir, a.processed, a.out, population=len(df))
    print(json.dumps({k: record[k] for k in ("n", "population", "by_split", "ids_sha256", "sheets")}))
    print("Fill the verdict column of part7_review.csv with ok or wrong, then run part7-tally.")
    return 0


def cmd_part7_tally(a) -> int:
    result = part7_tally(pd.read_csv(a.review, dtype=str), json.loads(a.sample.read_text(encoding="utf-8")),
                         a.reviewer, a.review_date, a.record_note)
    path = write_json(a.out / f"P2_part7_trimap_sample_check_{_stamp()}.json", result)
    print(json.dumps({k: result[k] for k in ("reviewer", "n_checked", "n_wrong", "wrong_share_ci95_clopper_pearson")}))
    print(path)
    return 0


def cmd_part9(a) -> int:
    from spv.common import seed_everything

    seed_everything(42)
    df = split_frame(a.metadata, None)
    images = lambda split: [a.image_dir / f"{n}.jpg" for n in df[df.split == split].image]  # noqa: E731
    sets = {"oxford_val": {"role": "decision", "paths": images("val")},
            "oxford_test": {"role": "report_only", "paths": images("test")}}
    labels = None
    if a.team_images:
        paths = sorted(a.team_images.glob("*.jpg"))
        if not paths:
            raise SystemExit(f"No JPEG images in {a.team_images}")
        sets["team"] = {"role": "report_only", "paths": paths, "private": True}
        labels = pd.read_csv(a.team_labels) if a.team_labels else None
    result = part9(a.manifest, sets, a.out, team_labels=labels)
    result["provenance"] = _provenance({"manifest": str(a.manifest), "split_version": "v1 (runs/data/metadata.csv)"})
    path = write_json(a.out / f"P2_part9_mask_conf_pipeline_{_stamp()}.json", result)
    for name, entry in result["sets"].items():
        print(name, entry["role"], "referred", entry["served"]["referred"], "->", entry["validated"]["referred"],
              "| changed verdict", entry["images_changed_verdict"])
    print("decision:", result["decision"], "|", path)
    return 0


def cmd_part14(a) -> int:
    from spv.common import seed_everything

    seed_everything(42)
    conf, iou, imgsz = 0.25, 0.70, a.imgsz
    if a.manifest:
        from spv.pipeline import Manifest
        m = Manifest.load(a.manifest)
        conf, iou, imgsz = m.segmenter_conf, m.segmenter_iou, m.imgsz
    gt_loader, cohort = None, ""
    if a.metadata:
        if not a.processed:
            raise SystemExit("--processed is required with --metadata (ground-truth masks).")
        from spv.segment import load_gt
        df = split_frame(a.metadata, a.split)
        names = df.image.tolist()
        cohort = f"Oxford-IIIT Pet split v1, {a.split} split, {len(names)} images"
        if a.limit:
            names = sorted(names)[:a.limit]
            cohort += f"; first {len(names)} by name"
        items = [(n, a.image_dir / f"{n}.jpg") for n in names]
        gt_loader = lambda name: load_gt(a.processed, name)[0]  # noqa: E731
    else:
        paths = sorted(p for p in a.image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        items = [(p.stem, p) for p in (paths[:a.limit] if a.limit else paths)]
        cohort = f"{len(items)} images without ground truth (smoke test, not evidence)"
    if not items:
        raise SystemExit("No images to compare.")
    result = part14(a.seg_weights, a.out, items, imgsz, conf, iou, gt_loader, cohort)
    result["reference_pytorch_test_metrics"] = REFERENCE["oxford_test_masks"]
    result["provenance"] = _provenance({"seg_weights_sha256": result["seg_weights_sha256"],
                                        "split_version": "v1 (runs/data/metadata.csv)"})
    path = write_json(a.out / f"P2_part14_seg_onnx_mask_parity_{_stamp()}.json", result)
    print(json.dumps({k: v for k, v in result["mask_comparison"].items() if not isinstance(v, (dict, str))}))
    print("raw:", json.dumps(result["raw_output_difference"]["max_abs_diff"]), "|", path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("part7-sheets", help="draw the sample and write the review sheets")
    s.add_argument("--metadata", type=Path, required=True)
    s.add_argument("--image-dir", type=Path, required=True)
    s.add_argument("--processed", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_part7_sheets)

    s = sub.add_parser("part7-tally", help="count the wrong masks in a completed review table")
    s.add_argument("--review", type=Path, required=True)
    s.add_argument("--sample", type=Path, required=True)
    s.add_argument("--reviewer", required=True, help="full name of the person who looked at the sheets")
    s.add_argument("--review-date", default=None, help="YYYY-MM-DD; default today (UTC)")
    s.add_argument("--record-note", default=None, help="how the verdicts reached the table, if not typed by the reviewer")
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_part7_tally)

    s = sub.add_parser("part9", help="pipeline at the served and at the validated mask confidence")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--metadata", type=Path, required=True)
    s.add_argument("--image-dir", type=Path, required=True)
    s.add_argument("--team-images", type=Path)
    s.add_argument("--team-labels", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_part9)

    s = sub.add_parser("part14", help="export YOLO11s-seg to ONNX and compare masks with PyTorch")
    s.add_argument("--seg-weights", type=Path, required=True)
    s.add_argument("--manifest", type=Path, help="served mask settings are read from it")
    s.add_argument("--metadata", type=Path)
    s.add_argument("--image-dir", type=Path, required=True)
    s.add_argument("--processed", type=Path)
    s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int, default=0, help="first N images by name; 0 = the whole split")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_part14)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
