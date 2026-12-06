# Reproduction

This document gives the shortest path from a clean checkout to (a) the
validation numbers, (b) a test submission, and (c) the geometry ablations. It
also lists what cannot be rebuilt from this repository and why.

---

## 1. Environment

- Python 3.10 or 3.11 (the original runs used 3.10–3.12).
- PyTorch 2.4–2.5 with CUDA 12.1 on Linux, or the macOS MPS/CPU build.
- `pip install -r requirements.txt` for the core pipeline and geometry.
- `pip install -r requirements-experiments.txt` for Mask2Former/USFM probes.
- `pip install -e .` makes the `umud` package importable from anywhere and
  installs the `umud-infer`, `umud-build`, `umud-fuse`, `umud-score` commands.

The original training used one GPU (RTX 3080 / 4080 SUPER class), four CPU
threads and 16 GiB host RAM. The full dataset is ~6.06 GB; the preprocessing
cache is ~1.53 GiB; test probability maps are ~618 MiB. Allow at least 10 GiB of
free disk for the environment, checkpoints and caches.

---

## 2. Data layout

Download the UMUD Challenge data from Kaggle and place it at the repository
root, keeping the public layout:

```
umud-dataset/
  apo_imgs_v1/apo_images_new_model_v1/*.tif        (1048)
  apo_masks_v1/apo_masks_new_model_v1/*.tif        (1048)
  fasc_imgs_v1/fasc_images_new_model_v1/*.tif      (2761)
  fasc_masks_v1/fasc_masks_new_model_v1/*.tif      (2761)
  test_images_v2/test_set_v2/*.tif                 (309)
```

The manifest paths are relative to the repository root and use the
`umud-dataset/...` prefix, so no path editing is needed. If your data lives
elsewhere, set `UMUD_DATA` and `UMUD_TEST_DIR` (see `umud/paths.py`).

Checkpoints are expected under `checkpoints/`. Generated arrays, probability
caches and submissions live under `artifacts/`, `cache/` and `submissions/`;
all three are gitignored. The retained submission CSVs are in
`results/submissions/`.

---

## 3. Rebuild the split and training arrays

```bash
# 512x768 images with >0.5 labels: the intermediate arrays used by the next step
python experiments/dice_goal/build_refprep.py

# 512x768 images with BOX labels: the training arrays for both final models
python experiments/dice_goal/build_clean_prep.py --label box --tasks apo,fasc

# 512x512 arrays for canonical model selection/reporting
python experiments/dice_goal/build_clean_prep.py --grid 512 --tasks fasc
```

`build_clean_prep.py` asserts that `group_id` and `component_id` do not cross
the train/validation boundary, and writes `X`, `Y`, `Y512`, `names`, `split`,
`group_id`, `component_id` to `artifacts/prep/clean_split_box/{apo,fasc}.npz`.

---

## 4. Train the two deployed models

```bash
# FASC: EfficientNet-B3 U-Net, Tversky is not used here; this is the BOX-label
# model that reaches Dice 0.45855.  The submitted 003 leg used the Tversky
# variant (below), selected by measurement error.
python experiments/dice_goal/train_native.py \
  --task fasc --encoder efficientnet-b3 --epochs 40 --bs 8 \
  --prep artifacts/prep/clean_split_box \
  --out artifacts/models/fasc_box_native_e40

# APO: EfficientNet-B4 U-Net, full 512x768 width, 40 epochs + SWA10
python experiments/dice_goal/train_native.py \
  --task apo --encoder efficientnet-b4 --epochs 40 --bs 6 \
  --prep artifacts/prep/clean_split_box \
  --patch-h 512 --patch-w 768 --select canonical --swa 10 \
  --out artifacts/models/apo_b4_fullw_e40
```

The FASC leg used in the submitted 003–012 candidates is the Tversky model at
384×576. Its trainer is `experiments/dice_goal/train_ref_enc.py` (CUDA only):

```bash
python experiments/dice_goal/build_refprep.py --size 384x576
python experiments/dice_goal/train_ref_enc.py \
  --task fasc --fold 0 --encoder efficientnet-b3 --epochs 40 --bs 8 \
  --loss tversky --tversky-alpha 0.3 --tversky-beta 0.7 \
  --prep artifacts/prep/refprep05_384 \
  --out artifacts/models/fasc_tversky --save-final --save-best
```

This writes `fasc_f0.pt` (the checkpoint named
`single_050_e40_tversky_fasc_f0.pt` in the reports). Expect the honest FL MAE
(3.748 mm) rather than the contaminated 3.244 mm figure. The repository retains
the evaluation and geometry code, not that checkpoint.

Approximate training time on the original hardware: FASC 25–45 min, APO
45–70 min for 40 epochs with SWA. The scripts write `history.json`/`.jsonl`
with epoch time, GPU peak and RSS.

---

## 5. Validate Dice and the measurement proxy

```bash
# canonical 512x512 FASC Dice
python experiments/dice_goal/eval_final.py \
  --task fasc --ckpt artifacts/models/fasc_box_native_e40/fasc_best.pt \
  --name fasc_e40 --input canonical --prep artifacts/prep/clean_split_512

# APO Dice at its training grid, probability resized to 512 for the canonical metric
python experiments/dice_goal/eval_final.py \
  --task apo --ckpt artifacts/models/apo_b4_fullw_e40/apo_best.pt \
  --name apo_b4 --input native --prep artifacts/prep/clean_split_box

# re-run the leak audit and assert the two Dice targets
python experiments/dice_goal/verify_goal.py \
  --fasc-ckpt artifacts/models/fasc_box_native_e40/fasc_best.pt \
  --apo-ckpt artifacts/models/apo_b4_fullw_e40/apo_best.pt
```

To reproduce the geometry ablation on the 418 FASC validation images:

```bash
# 1. shared APO maps for the FASC validation fold (512x512)
python experiments/two_model_geometry/build_apo_val_maps.py \
  --ckpt artifacts/models/apo_b4_fullw_e40/apo_best.pt

# 2. FASC validation probability maps for each model you want to compare
python experiments/two_model_geometry/infer_fasc_val.py \
  --ckpt artifacts/models/fasc_box_native_e40/fasc_best.pt --name box
python experiments/two_model_geometry/infer_fasc_val.py \
  --ckpt artifacts/models/fasc_tversky/fasc_f0.pt --name tversky

# 3. controlled PA/FL proxy and the segment-level oracle decomposition
python experiments/two_model_geometry/val_proxy.py --models tversky box
python experiments/two_model_geometry/val_segment_gap.py
```

`val_proxy.py` and `val_segment_gap.py` expect the APO maps in
`analysis/fasc_optimization/remote_apo_val/` and the FASC maps in
`experiments/two_model_geometry/valmaps/<name>/`. The original public-reference
maps (`refpub`) are not included; remove `refpub` from `--models` if you do not
have them.

---

## 6. Test inference and submission

```bash
# one APO + one FASC checkpoint over the 309 test frames; writes cache/<tag>/*
umud-infer \
  --apo artifacts/models/apo_b4_fullw_e40/apo_best.pt \
  --fasc artifacts/models/fasc_tversky/fasc_f0.pt \
  --tag ours003

# geometry -> submissions/ours003.csv
umud-build ours003 maps=ours003

# deployed 007 / 011 variants: centreline FL x0.9, with or without run-mean pooling
umud-build ours_007 maps=ours003 fl_mode=extend_centre fl_factor=0.9
python experiments/two_model_geometry/build_two_model.py ours_011 \
  --apo ours003 --pa ours003 --fl ours003 \
  --fl-mode extend_centre --fl-factor 0.9 --fl-run-pool mean
```

`umud-build` uses the per-image scale table at `cache/scale_test.csv`. The
retained table is `results/scale_test.csv`; copy it to `cache/` to skip the OCR
pass:

```bash
mkdir -p cache && cp results/scale_test.csv cache/scale_test.csv
```

If the table is absent, `umud.scale.test_scales()` recomputes it with RapidOCR
and the ruler tick detector, which takes a few minutes on CPU.

The score is computed on a ground-truth CSV:

```bash
umud-score submissions/ours_011.csv /path/to/test_ground_truth.csv \
  --compare submissions/ours_007.csv
```

The competition test ground truth is not public; this command is for the
validation fold or for the two numeric anchors (`IMG_00001/00002`).

---

## 7. Fusion

```bash
umud-fuse --out submissions/fused.csv \
  results/submissions/submission_ours_flrefpool_011.csv:0.4 \
  results/submissions/submission_repro_public_ens_001.csv:0.4 \
  results/submissions/submission_ours_best_003.csv:0.2
```

The retained 0.28653 fusion is
`results/submissions/submission_3way_ens_001.csv`; its component weights are
V5 0.4 + public 5-fold 0.4 + V4 0.2. The CSV can be submitted directly, but the
V5/V4 weights are not in this repository, so the fusion cannot be rebuilt from
scratch. `submission_4way_ens_001.csv` (0.28829) uses the same idea with a
different mixture.

---

## 8. What is not reproducible from this repository

| Missing artifact | Consequence |
|---|---|
| V5 hybrid FASC weights and V4 weights | the 0.28653 fusion CSV is included, but the ensemble cannot be retrained end-to-end |
| public reference R34 checkpoints/probability maps | `val_proxy.py --models refpub` and the public geometry review cannot be re-run exactly |
| the Tversky FASC checkpoint and APO validation probability cache | validation geometry numbers can be recreated only by retraining and re-inferring |
| test ground truth | LB scores are recorded from the competition; `umud-score` needs a GT CSV |
| two anchor images with numeric GT | the anchor score column in `geometry_ablation.csv` is from the released `sample_submission.csv`; use it only as a veto |

The retained submission CSVs and the split manifest are sufficient to verify the
reported leaderboard numbers and to re-run the split audit. They are not
sufficient to rebuild the best ensemble from raw data.

---

## 9. Numerical notes

- The original server used CUDA; some geometry experiments were repeated on an
  Apple M4/MPS. Repeating 003 on MPS gave PA mean 16.3217 vs 16.3210 (server),
  FL mean 85.889 vs 86.114 mm, MT per-image MAE 0.0039 mm. The differences are
  floating-point/interpolation details, not definition changes.
- Dice values in the reports use the canonical 512×512 protocol; native-canvas
  Dice is much lower and is not comparable.
- The `val_segment_gap.py` FL angle-oracle column is invariant by construction
  (it does not recompute intersections). Use `audit_oracles.py` for the
  corrected intervention.

---

## 10. Resource notes

- Training: one GPU, four CPU threads, up to 40–50 epochs per model. The
  original FASC run took 27.2 min (B0) and the APO B4 run ~57 min.
- Test inference: 309 images, two models, ~2–5 min on a modern GPU; probability
  cache ~618 MiB (float16).
- Validation analyses: 418 images, CPU-only, seconds to a few minutes; the U1
  chain audit used 4 CPU threads, 83 s of GPU inference and 121 s of CPU audit,
  with peak RSS ~1.9 GiB.
