# Dice goal experiments (Apo ≥ 0.85, Fasc ≥ 0.45)

Protocol: leak-audited `similarity090_v2` split (SHA-256
`4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4`):
2091 Fasc (1673 train / 418 val), 1048 Apo (838 / 210). No exact duplicate
image or decoded-gray hash crosses the split, no dHash pair ≤4 crosses it, and
no texture-similarity pair ≥0.90 crosses it. Groups/components are disjoint.

Dice: per-image mean, prob > 0.5, +1 smoothing, no TTA, no ensemble.
- **dice512box** — canonical V4/V5 protocol (the historical 0.3514 Fasc /
  0.8410 Apo numbers): native mask resized to 512×512 with `INTER_AREA > 0`
  when a side exceeds 512, else `NEAREST > 127`; probability resized to
  512×512 and thresholded.
- **dice_grid** — 512×768 training grid; label rule named in the row.
- **dice_native** — probability resized to the native mask canvas, mask > 127.

## Key finding: 0.5-threshold labels destroy the line topology

A 1-px line in a 1640×1080 mask covers 0.15 of a 512×768 pixel; `>0.5`
therefore keeps only a fraction of it. Measured connected components per
Fasc image at 512×768: **76.9 (train) / 47.5 (val) under >0.5**, versus
**15.4 / 14.8 under the canonical `>0` rule**. The true annotation has ~15–20
fascicles, so the 0.5 target is a field of dots. The first native run fitted
the training set *worse* than validation (train Dice 0.222 vs val 0.293 at
epoch 19): the 1640×1080 training source had broken targets.

## Runs

| run | task | labels | recipe | epoch | dice512box | dice_grid | dice_native |
|---|---|---|---|---:|---:|---:|---:|
| fasc_05_native_e40 | fasc | 0.5 @512×768 | B3, 1:1 crops 448×672, BCE+Dice, 40 ep | 22 | 0.3880 | 0.2686 (0.5) | 0.2819 |
| fasc_box_e40 | fasc | BOX @512×768 | same | 20 | **0.4585** | 0.4274 (BOX) | 0.2888 |
| apo_box_e40 | apo | BOX @512×768 | 448×672 crops, canonical selection | 30 | 0.8383 | 0.8379 (BOX) | 0.827 |
| apo_fullheight_e40 | apo | BOX @512×768 | full-height crops 512×704 | 28 | 0.8432 | 0.8273 (BOX) | 0.8279 |
| apo_bh_ft20 | apo | BOX @512×768 | + boundary loss 0.1, fine-tune | 1 | 0.8424 | — | — |
| apo_960_e30 | apo | BOX @640×960 | full-height 640×880, 1.25×, 30 ep | 24 | 0.8413 | 0.8399 | 0.8317 |
| apo_960_strong_e40 | apo | BOX @640×960 | full-height 640×880, strong aug | 9 (stopped) | 0.8156 | — | — |
| apo_b4_swa_e40 | apo | BOX @512×768 | 512×704 full-height, B4 + SWA | 31 | **0.8472** | 0.8467 | — |
| apo_b4_1152_ft15 | apo | BOX @768×1152 | fine-tune from B4 | 3 (stopped) | 0.8308 | — | — |
| apo_b4_cont20 | apo | BOX @512×768 | 512×704 B4 low-lr continuation + SWA | 1 | **0.8479** | 0.8476 | 0.8328 |
| apo_b4_cont2 | apo | BOX @512×768 | second low-lr continuation | 1 (stopped) | 0.8469 | — | — |
| apo_b4_960_ft20 | apo | BOX @640×960 | 1.25× fine-tune from B4 + SWA | 3 (stopped) | 0.8429 | — | — |
| apo_b4_960_e30 | apo | BOX @640×960 | 1.25× from scratch, B4 + SWA | 21 | 0.8421 | — | — |
| apo_b4_e60 | apo | BOX @512×768 | 512×704 B4, 60 epochs + SWA | 7 (stopped) | 0.8230 | — | — |
| apo_b5_e40 | apo | BOX @512×768 | 512×704 B5 (31.2M) + SWA | 21 | 0.8434 | 0.8424 | — |
| apo_b4_seed1_e40 | apo | BOX @512×768 | 512×704 B4, seed 1 + SWA | 27 | 0.8476 | 0.8455 | — |
| apo_b4_tversky_e40 | apo | BOX @512×768 | 512×704 B4 + Tversky 0.3/0.7 + SWA | 28 | 0.8457 | 0.8441 | — |
| apo_b4_clahe_e40 | apo | BOX @512×768 | 512×704 B4 + per-image CLAHE + SWA | 20 | 0.8395 | 0.8368 (SWA 0.8370) | — |
| apo_b4_scse_e40 | apo | BOX @512×768 | 512×704 B4 + scSE decoder + SWA | 31 | 0.8464 | 0.8458 (SWA 0.8459) | — |
| apo_b4_unetpp_e40 | apo | BOX @512×768 | 512×704 B4 + UNet++ decoder + SWA | 26 | 0.8472 | 0.8456 (SWA 0.8456) | — |
| apo_mit_b1_e40 | apo | BOX @512×768 | 512×704 MiT-B1 (SegFormer) + SWA | 37 | 0.8468 | 0.8453 (SWA 0.8453) | — |
| apo_b4_e60full | apo | BOX @512×768 | 512×704 B4, full 60-epoch OneCycle + SWA 15 | 35 | 0.8465 | 0.8434 (SWA 0.8435) | — |
| apo_b4_canon512_e40 | apo | canonical 512×512 | B4, 448×512 crops, labels == eval grid | 24 | 0.8410 | 0.8369 (SWA 0.8369) | — |
| apo_b4_canon512_ft15 | apo | canonical 512×512 | fine-tune cont20 at 512×512, lr 5e-5 | 3 | 0.8474 | 0.8445 (SWA 0.8445) | — |
| apo_b4_dlv3p_e40 | apo | BOX @512×768 | 512×704 DeepLabV3+ (B4) + SWA | 32 | 0.8405 | 0.8399 (SWA 0.8399) | — |
| fasc_square512_ft15 | fasc | BOX @512×512 | fine-tune from fasc_box_e40 | stopped (GPU memory) | — | — | — |

APO boundary fine-tune was stopped after 3 epochs: 0.8424 → 0.8374 → 0.8368,
i.e. it moved the wrong way. APO inference must use the training input scale:
the 640×960 model scores 0.8413 at 640×960 input but 0.8263 at 512×768 input.
The 1.25× B3 run did not beat the 512×704 B3 run (0.8432), and strong aug was
flat (0.8156 at ep9). The B4 encoder did help in the late epochs (0.8472 at
ep31); SWA over the last 10 epochs gave 0.8469. Subsequent attempts at the
remaining ~0.002 (low-lr continuation, second continuation, 1.25× fine-tune and
from-scratch, 60 epochs, B5, seed 1, Tversky, CLAHE) all landed at 0.8395–0.8479;
the low-lr continuation `apo_b4_cont20` remains the best at **0.8479**.

FASC canonical 0.4585 is measured with the input supplied directly at the
512×512 canonical grid (the model is fully convolutional); feeding 512×768 and
downsampling the probability gives 0.4335 on the ep14 checkpoint, i.e. the
direct canonical input is worth about +0.01.  APO's direct-512 input is worse
(0.8303 vs 0.8382), so APO uses 512×768 inference and probability resize.
APO post-processing (keep the 2 largest components) did not help (0.8272 vs
0.8382). A simple flood-fill hole fill is invalid for this topology: it fills
the background region enclosed between the two bands (0.72), not label holes.

## Attribution of the baseline (dice512box, 0.5-label native model, ep22)

| mask source | n | Dice |
|---|---:|---:|
| 1152×864 | 113 | 0.340 |
| 660×556 | 105 | 0.487 |
| 1088×644 | 75 | 0.308 |
| 760×500 | 45 | 0.428 |
| 512×512 | 25 | 0.274 |
| 800×600 | 17 | 0.478 |
| 1196×768 | 15 | 0.436 |
| 1340×810 | 14 | 0.377 |
| 1640×1080 | 2 | 0.001 |

Thin/high-resolution masks are the deficit; the 1088×644 source is absent from
training entirely. Threshold scan on the BOX model was flat (0.429–0.434 for
0.25–0.7), so the loss is not a threshold-calibration problem. Removing
predicted components with area < 40 px at 512×512 adds about +0.005.
