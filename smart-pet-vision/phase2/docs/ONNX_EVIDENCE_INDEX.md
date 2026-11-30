# ONNX evidence index

**Status (unchanged):** A9a, classifier ONNX parity, **passed** (max abs difference 2.98e-7 ≤ 0.001).
A9b, detector ONNX parity on the raw head, **failed** under its original bound ≤ 0.001 (0.0018–0.0020; re-run on 5 Nov with a new export: 0.0018 with one PyTorch thread, 0.0023 with two).
The bound is not relaxed. The service runs the **PyTorch** detector (`runs/manifest.json` points to
`.pt` files; `spv.serve` → `spv.pipeline`); no ONNX model is served or deployed.

## Four different measurements — do not merge them

| Measurement | Population | Result | Evidence (`report/evidence/`) |
|---|---|---|---|
| 1. Raw-head numerical difference (A9b) | 4 random 640×640 inputs, seed 0, CPU, FP32 | 0.0018 (acceptance run); 0.0020 (re-check); 0.00198–0.00201 over six export/runtime settings (31 Oct); 0.00183 (2 Nov); 0.0018 (one thread) and 0.0023 (two threads), new export, cloud CPU container (5 Nov) | `M8_onnx_parity.json`; `M8_onnx_parity_recheck_4inputs.json`; `M8_onnx_parity_recheck_variants.json`; `P2_gap_experiments_20261102.json` (`E_onnx`); `M8_onnx_parity_recheck_A9b_20261105.json` |
| 1a. Where the raw gap sits (diagnosis, not a criterion) | same 4 inputs, float64 PyTorch reference | box channels (pixels) 0.00183, score channels 1.5e-7; vs float64: PyTorch FP32 0.00182, ONNX 0.00096; other PyTorch CPU backends 0.00122 / 0.00110 | `P2_gap_experiments_20261102.json` (`E_onnx.channel_diagnosis`, `E2_onnx_pytorch_backend`) |
| 1b. Stage-by-stage cause (diagnosis, not a criterion; 5 Nov) | same 4 inputs, intermediate outputs of the same graph | neck features differ by ≤ 3.6e-5 (float32 vs float64 PyTorch: ≤ 3.9e-5); box difference ≤ 8e-5 grid cells at every level, multiplied by the stride, so the maximum is always a box height/width at a stride-32 anchor (415–601 px, 6–74 float32 ulps); scores ≤ 1.4e-7; vs float64: PyTorch FP32 0.00188, ONNX 0.00096; PyTorch against itself: one vs two threads 0.0019, oneDNN off 0.0016 | `M8_onnx_parity_recheck_A9b_20261105.json` (`root_cause_diagnosis`) |
| 2. Final detections at the operating point (conf 0.40, NMS 0.50), same letterboxed input for both backends | first 50 Oxford test images, CPU (population as stated in the report; not recorded in the file) | same count and classes 100%; largest final-box difference 0.00027 px | `M8_onnx_parity_recheck_A9b_20261103.json` (variant A, `real_images_50`) |
| 2b. Same check on another cohort | first 50 sorted, previously inspected team photos, CPU | same count and classes 100%; 0.00055 px | `M8_onnx_final_agreement_team50_20261103.json` |
| 3. Task metric | Oxford test, 1,106 images, 640 px, conf 0.001 evaluation | mAP50 0.98252 (ONNX) vs 0.98357 (PyTorch); mAP50–95 0.85176 vs 0.85000 — close, not identical | `P2_gap_experiments_20261102.json` (`E_onnx`) |
| 4. Speed | T4 machine, 50 Oxford test images cycled, 200 timed | ONNX row p95 364.3 ms with the detector on the CPU execution provider — not a like-for-like comparison with the PyTorch T4 row | `M8_benchmark_onnx_detector.json`, `M8_benchmark_pytorch.json` |

Agreement in rows 2 and 2b holds for those 50-image cohorts only; it does not change A9b, which is
defined on the raw head.

## Segmenter (added 30 November 2026, after the Phase 2 feedback)

The Phase 2 feedback noted that only the detector and the classifier had been exported. The delivered
YOLO11s-seg checkpoint (sha256 `868f3842…`) was exported with the detector's settings (opset 17, FP32,
fixed 1×3×640×640 input) and compared with PyTorch. Pass rule written in
`tools/close_phase2_feedback.py` before the run: mean mask IoU ≥ 0.99, same instance count on ≥ 98% of
the images, mIoU and Dice within 0.005. A9b is defined on the detector and is not affected.

| Measurement | Population | Result | Evidence (`report/evidence/`) |
|---|---|---|---|
| S1. Final masks at the served settings (conf 0.25, NMS 0.70, full-resolution masks), same square letterboxed input for both backends | Oxford test, 1,106 images, CPU | mean mask IoU PyTorch vs ONNX 0.9999999 (lowest image 0.99997); identical masks on 1,098 of 1,106; same instance count on 1,106 of 1,106; rule passed | `P2_part14_seg_onnx_mask_parity_20261130.json`, `phase2_feedback_20261130/part14_per_image.csv` |
| S2. Task metric against the trimap body masks, same run | Oxford test, 1,106 images | mIoU 0.92296 (ONNX) vs 0.92296 (PyTorch); Dice 0.95862 vs 0.95862 | same files |
| S3. Raw outputs (reported, not a criterion) | 4 random 640×640 inputs, seed 0, CPU, one PyTorch thread | decoded head 0.00067 (box channels, pixels); class scores 1.3e-7; mask coefficients 7.9e-6; prototype masks 8.3e-6 | `P2_part14_seg_onnx_mask_parity_20261130.json` (`raw_output_difference`) |

Run: notebook `12_phase2_feedback_closure.ipynb`, Colab CPU runtime, code commit `428b906`, 30 November
2026. Reproduce: `python tools/close_phase2_feedback.py part14 --seg-weights <best.pt> --manifest
runs/manifest.json --metadata runs/data/metadata.csv --image-dir <images> --processed <processed>
--out <new folder>`. The exported file (40.5 MB, sha256 `ad6a5cb1…`) is kept in the team Drive, not in Git.
No ONNX model is served.

## Historical result kept as is

`M8_onnx_parity_real_images.json` (50 images): 98% same count and classes, largest final-box shift
28.7 px. That run did not give both backends the same square input, so it is confounded by
pre-processing and is not attributed to the export. The file is kept unchanged; rows 2 and 2b repeat
the check with the same input for both backends. `M8_onnx_parity_real_images_3.json` is an earlier
3-image check (0.00012 px) and is too small to support a claim.

## Missing or limited metadata (stated, not filled in)

- `M8_onnx_parity.json` records the values only; its versions and protocol are those of notebook
  `05_integration.ipynb` (seed 0, 4 inputs), not stored in the file.
- `M8_onnx_parity_real_images.json` does not record the pre-processing each backend received.
- The exported `best.onnx` files are not in Git or in the release package (regenerated by
  `spv.deploy.export_yolo_onnx`); their hashes were not recorded with every run.
- Notebook 11 (`P2_gap_experiments_20261102.json`) ran with ONNX Runtime 1.31.1 in Colab; the pinned
  version in `../requirements.txt` is 1.31.0.
- `M8_onnx_parity_recheck_variants.json` (31 Oct) and `M8_onnx_parity_recheck_A9b_20261103.json`
  (3 Nov) share the raw-head protocol; the 3 Nov file adds row 2 for variant A only and does not
  record which 50 images were used.

## Reproduce (existing tools; CPU, minutes, no training; needs the private detector weights)

```bash
cd smart-pet-vision/phase2
# export a new candidate next to the weights (never overwrites an existing export)
PYTHONPATH=src python -c "from pathlib import Path; from spv.deploy import export_yolo_onnx; print(export_yolo_onnx(Path('runs/detect/yolo11s_det/weights/best.pt'), 640, Path('scratch/best_candidate.onnx')))"
# 1. raw-head parity (A9b protocol: seed 0, 4 inputs)
PYTHONPATH=src python -c "from pathlib import Path; from spv.deploy import yolo_parity; print(yolo_parity(Path('runs/detect/yolo11s_det/weights/best.pt'), Path('scratch/best_candidate.onnx'), 640))"
# 1a. per-channel diagnosis
PYTHONPATH=src python tools/onnx_channel_diagnosis.py --weights runs/detect/yolo11s_det/weights/best.pt --onnx scratch/best_candidate.onnx --out scratch/onnx_channels.json
# 1b. gate re-run plus stage-by-stage cause (stride, ulp, float64, threads, oneDNN)
PYTHONPATH=src python tools/a9b_root_cause.py --weights runs/detect/yolo11s_det/weights/best.pt --onnx scratch/best_candidate.onnx --out scratch/a9b_root_cause.json
```

Note: Ultralytics' export sets PyTorch to one CPU thread for the rest of the process, so a parity
check run in the same process as an export uses one thread; on the 5 Nov host this gave 0.0018,
a new process with two threads 0.0023. Both fail A9b.

| 1c. Candidate detector (corrected labels, Kaggle, 5 Nov; not served) | same bound | 4 random inputs 0.00073 (pass); 50 real validation images 0.0073 (fail; served detector 0.0045 on the same images); counts/classes identical, final boxes within 0.0002 px | `P2_m4_corrected_candidate_kaggle_20261105.json` (as reported by the run) |

## Why A9b fails (5 Nov diagnosis)

The difference behaves like float32 rounding rather than a wrong operator. It is already present
before the detection head (the three neck feature maps differ by up to 3.6e-5, the same size as
float32 against float64 PyTorch), stays below 8e-5 grid cells in the box decoder, and is then
multiplied by the stride (8, 16, 32) to give pixels. At a stride-32 anchor with a box of 400–600 px a
float32 step is 3–6e-5 px, so 0.001 px is about 16–33 steps. PyTorch on the same CPU differs from
itself by more than 0.001 when only the thread count (0.0019) or the convolution library (0.0016)
changes, and ONNX Runtime is closer to a float64 run than PyTorch float32 is (0.00096 vs 0.00188).
The A9b bound is therefore stricter than the run-to-run variation of its own reference on this
hardware. A9b stays failed: the bound was fixed in advance and is not changed after the result.
For context only: the PyTorch tutorial on ONNX Runtime checks agreement with a relative tolerance
(`rtol=1e-3`, `atol=1e-5`, https://docs.pytorch.org/tutorials/advanced/super_resolution_with_onnxruntime.html).
A future export would need a parity test fixed before the run that accounts for the output scale
or compares decisions.

Rows 2–4 come from Colab runs: row 3 and row 1a from notebook 11 (`11_phase2_gap_experiments`, saved
as `P2_gap_experiments_20261102.json`), row 4 from notebook 05; the final-detection check is
`spv.deploy.yolo_parity_real`, used by notebooks 05 and 09. The notebooks in `notebooks/` are saved
without outputs; executed copies are listed in the release package index. Oxford test images and,
for row 2b, the private team photos are needed. Results of a new run are new evidence with their own
date; they do not replace the files above and do not change A9b.
