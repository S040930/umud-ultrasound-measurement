# Method

This document describes the measurement pipeline, the physical definitions, and
the evaluation protocol. The code lives in [`umud/`](../umud); the experiment
history is in [`docs/results.md`](results.md).

---

## 1. Task and official metric

The UMUD Challenge asks for three measurements per ultrasound frame:

| Target | Meaning | Tolerance τ |
|---|---|---:|
| MT | muscle thickness, perpendicular distance between the two aponeuroses | 3 mm |
| PA | pennation angle between a fascicle and the deep aponeurosis | 6° |
| FL | fascicle length, extended to both aponeuroses | 12 mm |

The official score is the mean of the tolerance-normalised absolute errors:

```
score = (1/3) · ( MAE_PA/6 + MAE_FL/12 + MAE_MT/3 )
```

Lower is better. Per unit of error the cost is `1/18` per degree of PA, `1/36`
per mm of FL and `1/9` per mm of MT, so MT is the most expensive target per
millimetre and FL the cheapest.

**Metric reconstruction.** For most of the project the internal proxy was

```
proxy = (1/3) · Σ 2·MAE_target / mean(GT_target)
```

which, with validation means PA 21.62°, FL 49.14 mm, MT 14.22 mm, gives
`0.0308/°`, `0.0136/mm` and `0.0469/mm`. The official weights are
`0.0556/°`, `0.0278/mm` and `0.111/mm`. The proxy under-weighted every target,
but MT most of all (official MT/PA = 2.0 vs 1.52 in the proxy). This explains
part of why local Dice/MAE gains did not transfer to the leaderboard. The
implementation is [`umud/metrics.py`](../umud/metrics.py).

---

## 2. Data and split

- FASC: 2,761 image/mask pairs; APO: 1,048 pairs; test: 309 frames.
- The controlled split (`proposed_similarity_split_090_v2.csv`) keeps 2,091
  FASC images (1,673 train / 418 validation) and 1,048 APO images
  (838 / 210). The remaining 670 FASC images were removed by content
  deduplication.
- The split is **group-disjoint and component-disjoint**. Audit code checks:
  exact file SHA-256, decoded-gray SHA-256, dHash distance ≤ 4, and thumbnail
  texture cosine similarity ≥ 0.90. All cross-split counts are zero for the
  controlled split; `group_id` and `component_id` do not cross either.
- The manifest and its SHA-256 are included at
  [`analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv`](../analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv).
  Scripts assert the digest before reading.

The audit details, including the resampling and texture analyses that motivated
the split, are in
[`analysis/data_alignment_audit/`](../analysis/data_alignment_audit).

**Label rule matters.** Fascicle annotations are 1-pixel polylines on a native
canvas that can be larger than the training grid. Resizing with
`INTER_AREA > 0.5` turns many lines into dotted fragments: at 512×768 the
training labels had **76.9 connected components per image**, versus **15.4**
under the canonical `>0` (BOX) rule. The true annotation has roughly 15–20
fascicles. The BOX rule (`INTER_AREA > 0` when downsampling, else
`NEAREST > 127`) is used everywhere in the final models. See
[`analysis/data_alignment_audit/resampling_findings.md`](../analysis/data_alignment_audit/resampling_findings.md).

---

## 3. Segmentation

Two independent single-channel U-Nets from
[`segmentation_models_pytorch`](https://github.com/qubvel/segmentation_models.pytorch):

| Leg | Encoder | Input | Loss | Notes |
|---|---|---|---|---|
| APO | EfficientNet-B4 | 512×768 (full width) | BCE + soft Dice | 40 epochs, SWA over the last 10 |
| FASC | EfficientNet-B3 | 384×576 (3:2) | BCE + Tversky (α=0.3, β=0.7) | 40 epochs, thin-line foreground |

Both legs are fed at their training aspect ratio. The first submission squashed
1200×800 frames to 512×512, which biased PA by about 0.85°; preserving the 3:2
aspect fixed it.

Training code is in [`experiments/dice_goal/`](../experiments/dice_goal)
(`train_native.py`, `build_clean_prep.py`). Inference is in
[`umud/seg.py`](../umud/seg.py) and [`umud/infer.py`](../umud/infer.py). Each
probability map is cached as float16, so geometry experiments can be re-run
without touching the networks.

---

## 4. Per-image physical scale

Test frames are screenshots from three devices, most non-uniformly resized to
1200×800. A single isotropic scale is therefore wrong: x and y need separate
values `sx`, `sy` in pixels per millimetre.

`umud/scale.py` classifies each frame by layout:

| Layout | `sy` | `sx` |
|---|---|---|
| Siemens | depth-ruler span / OCR depth label | `sy × 1.125` (1152×864 → 1200×800) |
| Telemed | left ruler, 10 mm per tick | bottom ruler, 10 mm per tick |
| Crop | bottom ruler | `sy` |
| Lumify | depth-ruler span / OCR depth label | `sy ×` width/height of the round “P” icon |

`regular_train()` finds the longest evenly spaced run of thin bright ticks in a
1-D profile; `RapidOCR` reads the depth label. Missing OCR values are borrowed
from frames with an identical ruler; outliers are snapped to device/depth
medians. The resulting table for the 309 test frames is
[`results/scale_test.csv`](../results/scale_test.csv).

Why it matters: separating `sx` and `sy` was an LB-verified improvement in the
public reference notebook (0.616 → 0.547). Keeping the native aspect ratio also
removed a systematic ~0.85° PA bias in this project's first submission.

---

## 5. Geometry

All geometry is computed in millimetres: coordinates are multiplied by
`mx = (original_width / map_width) / sx` and `my = (original_height / map_height)
/ sy`. This handles non-square pixels and non-uniform resizing explicitly.

### 5.1 Aponeurosis curves

`aponeuroses(p_apo, mx, my)` thresholds the APO probability map at 0.5, takes
connected components, and keeps components spanning at least 3% of the image
width. Components closer than 4 mm in depth are merged (fragmented or double
lines). Bands are ordered by depth, non-maximum bands closer than 6 mm are
dropped, and each band is fitted with a quadratic (linear if its horizontal
extent is < 15 mm) separately for its centreline, upper edge and lower edge.

The result is `(superficial, deep)`, each with polynomial fits `c`, `top`, `bot`
and the horizontal support `[lo, hi]`.

### 5.2 MT

Three vertical lines at 20%, 50% and 80% of the shared aponeurosis span:

```
MT(x) = deep.top(x) − sup.bot(x)          # inner-to-inner
MT    = mean over the three x positions
```

`centre_vertical` and `centre_minus_half` are available for comparison; the
inner-vertical definition agrees with the public reference within 0.04 mm MAE on
the 309 test frames, and global/conditional MT corrections were all negative on
the LB.

### 5.3 PA

Fascicles are the connected components of `p_fasc > 0.5` with area ≥ 6 px that
are long and thin: the SVD major axis must be at least 3× the minor axis and the
projected length at least 4 mm. For each segment at `(cx, cy)` with angle `ang`:

```
PA_seg = |wrap(ang − slope(deep.centre, cx))|          # 2° < PA_seg < 60°
depth  = (cy − sup.centre(cx)) / (deep.centre(cx) − sup.centre(cx))
```

The image-level PA is a length-weighted linear fit of `PA_seg` against relative
depth, evaluated at **0.9** (the deep insertion). If there are fewer than five
segments or the depth span is under 0.2, it falls back to the length-weighted
median. The depth-fit choice was LB-verified in the public notebook
(0.442 → 0.416); a weighted median was worse on the controlled proxy
(1.60° → 3.10°).

### 5.4 FL

Each fascicle's centreline is extended along its own angle to both aponeuroses.
The intersection with a polynomial is the root nearest the segment centre:

```
p_sup  = intersect(cx, cy, ang, sup_line)
p_deep = intersect(cx, cy, ang, deep_line)
FL_seg = |p_sup − p_deep|
```

`sup_line` / `deep_line` are the **inner edges** for the legacy variant and the
**centrelines** for the deployed variant. Valid intersections are those with
`10 < FL_seg < 300` mm; the image-level FL is their length-weighted median. If
no valid intersection exists, the fallback is `MT / sin(max(PA, 3°))`.

The deployed variant uses `fl_mode="extend_centre"` and `fl_factor=0.9`. The
0.9 is a leaderboard-calibrated correction for the remaining deep-insertion
angle change; it is **not** independently validated on physical ground truth.
Do not tune `fl_factor` on local validation: prediction and GT are multiplied by
the same factor, so local MAE falls linearly with it and the value is
unidentifiable locally (see [`docs/results.md`](results.md#the-fl_factor-trap)).

### 5.5 Run pooling

Near-identical frames come from 5-frame video runs. `make_sub.video_runs()`
computes a 16×16 dHash for every frame, builds a union-find graph over pairs
with Hamming distance ≤ 12, and pools PA (and optionally FL) within each run.
For PA, all segments in the run are concatenated and the depth fit is redone;
for FL, the per-frame values are averaged. Pooling FL within runs was worth
**−0.00992 LB** on its own — far more than the local consensus predicted.

### 5.6 robust_v1

`geometry.measure_robust()` is the guarded variant produced by the U1 chain
audit. It keeps the legacy `measure()` byte-for-byte and adds:

- a **hard segment-length partition**: segments shorter than 4 mm cannot enter
  the long-segment table; 1.5–4 mm segments form a separate short table;
- **PA support checks**: the depth fit is only used if it has at least five
  segments, a depth span ≥ 0.2, extrapolation to 0.9 ≤ 0.15, and residual
  RMS ≤ 3°;
- a **short-segment consensus** fallback: at least three segments, 6 mm total
  support, 60% of visible length, and MAD ≤ 3°;
- an **FL fallback guard**: invalid intersections are counted, and the sine
  fallback is only used if MT and the resulting length are finite and in range.

It is exploratory: on U1 e22 it reduced FL MAE from 5.628 to 4.839 mm but raised
PA MAE from 2.290° to 2.459°, leaving the combined proxy essentially unchanged
and the bootstrap interval crossing zero.

---

## 6. Measurement-level fusion

The score is computed on PA/FL/MT, so fusion is done on those three values:

```
out[target] = Σ w_i · submission_i[target],   Σ w_i = 1
```

with clipping to the competition ranges. Probability-map averaging is avoided:
averaging thin fascicle maps blurs the 1-px lines and the aponeurosis band
thickness that the geometry depends on. The implementation is
[`umud/fusion.py`](../umud/fusion.py); the retained 0.28653 fusion weights are
V5 0.4 + public 5-fold 0.4 + V4 0.2.

---

## 7. Error decomposition

The core diagnostic is an **oracle substitution** at the image level, computed on
the 418 FASC validation images with one fixed APO map and one fixed geometry:

| Segment set | What it holds fixed |
|---|---|
| `pred` | the model's predicted segments, positions and angles |
| `angle-oracle` | predicted selection/positions; matched segments get GT angles |
| `selection-oracle` | only GT segments that the model detected |
| `gt` | all GT segments (upper bound) |

Matching is by midpoint distance ≤ 1.35 mm and angle difference ≤ 15°.

The first implementation (`val_segment_gap.py`) changed only the reported angle
and kept the precomputed intersection length, which makes the FL angle-oracle
column invariant **by construction**. The U1 chain audit (`audit_chain.py`,
`audit_oracles.py`) fixed this by recomputing every intersection and
aggregation after each intervention. Both tables are reported in
[`results/oracle_decomposition.csv`](../results/oracle_decomposition.csv), with
the construction caveat in the `note` column.

A separate image-level decomposition
([`analysis/fasc_optimization/error_decomposition.py`](../analysis/fasc_optimization/error_decomposition.py))
measures line width, local shift, coverage, extra responses and ridge
post-processing on the pixel masks.

---

## 8. Dice protocols

Three Dice numbers appear in the reports; they are not interchangeable:

- **canonical 512×512** — the project's historical protocol: native mask
  resized to 512×512 with `INTER_AREA > 0` when a side exceeds 512, else
  `NEAREST > 127`; prediction probability resized to 512×512 and thresholded at
  0.5; per-image mean with +1 smoothing. This is comparable to the historical
  0.3514/0.8410 baselines.
- **grid 512×768** — the training grid against the training label rule.
- **native** — probability resized back to the native mask canvas. A 1-px
  polyline is extremely sensitive to a 1-px vertical shift here (Dice ≈ 0.03
  even for a perfect line shifted by one pixel), so this protocol is not used
  for model selection.

FASC canonical Dice 0.45855 and APO 0.8504 refer to the canonical protocol.

---

## 9. Design decisions worth keeping

1. **Preserve aspect ratio at inference.** Squashing to a square biases PA.
2. **Use the BOX label rule for thin lines.** `>0.5` fragments them.
3. **Select models on measurement error, not Dice.** The two disagree
   repeatedly in this dataset.
4. **Use centreline FL with ×0.9 and run pooling.** Both were LB-verified; both
   reduce variance as well as bias.
5. **Never tune a pure scale factor on local MAE.** It is unidentifiable.
6. **Audit the split before trusting a validation gain.** The fixed split had
   near-duplicate frames and texture groups; the controlled split removes them.
