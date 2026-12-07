# Results

All numbers below come from the retained reports and artifacts. The machine-
readable tables are in [`results/`](../results); the experiment code is under
[`experiments/`](../experiments) and [`analysis/`](../analysis).

---

## 1. Competition context

- 689 teams; 309 test frames; private Leaderboard.
- Official metric: `mean(MAE/τ)`, τ = 6° / 12 mm / 3 mm.
- Best **verified** public-LB artifact in this repository: **0.28653**
  (`fusion_v5_public5fold_v4.csv`).
- Best **single-model / no-fusion** artifact: **0.31673** (`fl_centreline_runmean.csv`).
- Participant-reported final private-LB score: **0.27686**, rank **143/689**.
  The corresponding CSV is not among the retained artifacts, so it cannot be
  independently checked here. The verified number is 0.28653.

---

## 2. Verified leaderboard ledger

| Candidate | File | Recipe | Public LB |
|---|---|---|---:|
| 3-way fusion | `fusion_v5_public5fold_v4.csv` | V5 0.4 + public R34 5-fold 0.4 + V4 0.2; measurement fusion | **0.28653** |
| 4-way fusion | `fusion_4way.csv` | V5 + single/5-fold + V4 | 0.28829 |
| own single + 5-fold fusion | `fusion_own_single_5fold.csv` | own single + own 5-fold | 0.30414 |
| V5 + public single + V4 fusion | `fusion_v5_public_single_v4.csv` | V5 + public single + V4 | 0.30835 |
| FL run-mean + PA shrink | `fl_runmean_pa_shrink.csv` | FL-runmean + single-frame PA shrink | 0.31672 |
| FL centreline + run-mean | `fl_centreline_runmean.csv` | FL-centreline + FL run pooling | **0.31673** |
| FL centreline ×0.9 | `fl_centreline_x0.9.csv` | baseline + FL centreline ×0.9 | 0.32665 |
| Public-R34 PA (rejected) | `public_r34_pa_rejected.csv` | FL-centreline + public R34 PA | 0.32867 |
| Baseline | `baseline_b4_b3tversky.csv` | B4 APO + B3 Tversky FASC | 0.33138 |
| Public-R34 single fold | `public_r34_single_fold.csv` | public R34 single fold | 0.33515 |
| Geometry avg (rejected) | `geometry_avg_pa08_rejected.csv` | baseline + `fl_mode=avg` + `pa_at=0.8` | 0.34076 |
| FL-MAE FASC (rejected) | `fasc_flmae_rejected.csv` | baseline with FL-MAE-selected FASC | 0.34237 |
| own R34 5-fold | `own_r34_5fold.csv` | own 5-fold | 0.36105 |
| own R34 single fold | `own_r34_single_fold.csv` | own single fold | 0.37560 |
| UltraSam U1 e22 robust | `ultrasam_u1e22_robust.csv` | UltraSam U1 e22 + robust_v1 | 0.37925 |
| public R34 5-fold | `public_r34_5fold.csv` | public 5-fold | 0.3806 |
| early own R34 5-fold | `own_r34_5fold_early.csv` | early own 5-fold | 0.40106 |
| first version (square FASC) | `first_square_fasc.csv` | first version, square FASC input | 0.40519 |

The CSVs are in [`results/submissions/`](../results/submissions). The ledger is
also in [`results/leaderboard.csv`](../results/leaderboard.csv).

---

## 3. Geometry ablation

The controlled comparison uses the same two models and changes only the
geometry. `consensus error` is the per-image median of five non-project
submissions; it is a relative indicator (Spearman 0.80 with known LB), not truth.
`anchor score` is the mean normalised error on the only two frames with numeric
ground truth; it can reject a clearly bad change but cannot rank candidates.

| Candidate | Change | PA mean | FL mean | Within-run FL sd | Consensus | Anchor | Public LB |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | inner-edge FL ×1.0 | 16.32 | 86.11 | 3.34 | 0.296 | 0.847 | 0.33138 |
| FL-centreline | centre-line FL ×0.9 | 16.32 | 82.65 | 2.61 | 0.278 | 0.827 | 0.32665 |
| FL-runmean | + FL run-mean | 16.32 | 82.65 | **0** | 0.276 | 0.827 | **0.31673** |
| PA-shrink | + PA shrink 15% | 16.24 | 82.65 | **0** | 0.275 | 0.825 | 0.31672 |
| Public-R34 PA | + public R34 PA | 16.33 | 82.65 | 0 | 0.270 | 0.822 | 0.32867 |
| Public reference | public geometry | 16.53 | 82.81 | 2.66 | 0.236 | 0.658 | 0.33515 |

Readings:

- **FL-centreline − baseline = −0.00473.** Changing the FL definition from inner edge ×1.0 to
  centreline ×0.9 reduced within-run FL sd from 3.34 to 2.61 mm and FL mean from
  86.1 to 82.7 mm. This is the one LB-verified geometry step.
- **FL-runmean − FL-centreline = −0.00992.** Run-mean pooling drives the within-run sd to zero.
  The local consensus predicted only ~0.001–0.002; it badly under-estimated a
  variance-reduction intervention.
- **PA-shrink − FL-runmean = −0.00001.** Single-frame PA shrinkage is neutral.
- **Public-R34 PA − FL-centreline = +0.00202.** The public R34 PA leg looked 0.17° better on
  validation, but 80.6% of the validation images were in its training fold; the
  advantage did not transfer. This is the counter-example to sorting PA changes
  by the local consensus: the consensus preferred Public-R34 PA (0.270 vs 0.278), the LB
  did not.
- The public reference has a better consensus and anchor score but a worse LB
  (0.33515). The consensus is not a substitute for the leaderboard.

The full table is [`results/geometry_ablation.csv`](../results/geometry_ablation.csv).

### The `fl_factor` trap

`measure()` computes `fl_mm = fl_raw * fl_factor` for both prediction and GT.
Local MAE therefore falls linearly with the factor: a sweep gave FL MAE 2.573 →
2.002 mm when the factor went from 1.0 to 0.7, exactly the scaling prediction.
Setting it to zero would give MAE = 0. The value is unidentifiable on local
validation and must be calibrated on the leaderboard. The deployed 0.9 comes
from the public notebook's LB evidence, not from a local optimum.

---

## 4. Validation metrics

| Metric | Value | n | Protocol |
|---|---:|---:|---|
| APO Dice | 0.8504 / 0.8505 | 210 | canonical 512², two seeds, best epoch |
| APO Dice, 5-fold pooled | 0.82876 | 1048 | per-fold SWA, no epoch selection |
| FASC Dice | 0.45855 | 418 | canonical 512², BOX labels, best epoch |
| FASC Dice, `>0.5` labels | 0.38801 | 418 | same recipe |
| MT MAE | 0.311 mm | 210 | B4 APO 512×768, inner-vertical |
| MT median / p90 AE | 0.132 / 0.421 mm | 210 | |
| MT Pearson r | 0.974 | 210 | |
| MT bias (pred − GT) | −0.19 mm | 210 | |
| PA matched-segment angle MAE | 1.061° | 418 | Tversky FASC |
| PA matched-segment angle MAE | 1.045° | 418 | public R34 |
| PA image-level MAE | 1.705° | 418 | Tversky, controlled APO |
| FL image-level MAE | 3.11 mm | 418 | Tversky, controlled APO |
| FASC segment detection | 0.607 | 418 | matched / GT |
| FASC extra segments | 2.82 / image | 418 | |

The matched-segment angle error (1.05°) is at the **1-pixel annotation noise
floor**: a 1-px line on the 512 grid implies roughly this angular uncertainty.
Further model capacity did not move it: Tversky 1.061°, public R34 1.045°, BOX
1.079°. The differences between models are in **detection and extra segments**,
not angle precision.

APO five-fold per-fold Dice: 0.85319 / 0.79584 / 0.82577 / 0.82409 / 0.84498.
The 0.85 single-fold result is an easier fold; the pooled 0.82876 is the honest
five-fold number. This is a limitation, not a hidden success.

---

## 5. Oracle decomposition

### 5.1 Two-model geometry study (first version)

Controlled APO, 512 grid, 0.09 mm/px, 418 FASC validation images.

| Model | PA pred | PA angle-oracle | PA selection-oracle | FL pred | FL angle-oracle | FL selection-oracle |
|---|---:|---:|---:|---:|---:|---:|
| Tversky B3 | 1.705° | **1.479°** | 1.637° | 3.11 mm | 3.11 mm | 3.02 mm |
| public R34 | 1.532° | **1.348°** | 1.581° | 3.25 mm | 3.25 mm | 3.00 mm |
| BOX B3 | 1.906° | **1.733°** | 2.061° | 3.98 mm | 3.98 mm | 4.23 mm |

Segment-level context (Tversky): 11.93 GT segments/image, 9.74 predicted, 6.92
matched, 2.82 extra; angle MAE 1.061°.

Interpretation at the time: PA is angle-dominated (angle oracle helps more than
selection oracle), FL is extrapolation-dominated (neither oracle moves it). The
PA conclusion survived; the FL conclusion needed a correction.

**Construction caveat.** `val_segment_gap.py` replaces the reported angle but
keeps the intersection length `FL_seg` computed from the original angle. The FL
angle-oracle column is therefore invariant **by construction**, not an empirical
finding. The selection oracle is still informative: it changes FL only from 3.11
to 3.02 mm.

### 5.2 U1 chain audit (corrected version)

`audit_oracles.py` recomputes every intersection, length filter and aggregation
after each intervention. On UltraSam U1 e22:

| Intervention | FL MAE |
|---|---:|
| predicted | 5.6281 mm |
| angle oracle (intersections recomputed) | **5.1220 mm** |
| angle + position oracle | 5.0361 mm |
| selection oracle (matched GT segments only) | 6.6265 mm |

So FL **does** respond to angle once the geometry is recomputed, but the
response is modest; deleting unmatched segments makes it worse. The dominant
term remains the extrapolation/fallback chain.

The stage audit found the specific failure path: on `image_2583`, seven short
segments spanned relative depth 0.24–0.58, the depth fit extrapolated to 0.9
gave PA 1.99°, no intersection passed the 10–300 mm filter, and the unguarded
sine fallback produced **436.6 mm** FL while the pipeline still reported
`ok=True`. That single image contributed +0.842 mm to the 418-image FL MAE,
while the whole e22-vs-B0 regression was +0.441 mm. The fix is a guarded
fallback, not deleting the image.

FL branch decomposition for U1 e22 (contribution to the total FL MAE difference
vs B0, in mm):

| Branch | e22 |
|---|---:|
| valid-intersection aggregation | −0.54992 |
| sine fallback | +0.80474 |
| constant fallback | +0.18640 |
| **total** | **+0.44122** |

The gains on images with valid intersections were cancelled by the fallback
branch. This is a measurement-pipeline failure, not evidence that the UltraSam
representation is worse.

The machine-readable table is
[`results/oracle_decomposition.csv`](../results/oracle_decomposition.csv); the
full report is
[`analysis/fasc_optimization/u1_chain_20261115/REPORT.md`](../analysis/fasc_optimization/u1_chain_20261115/REPORT.md).

---

## 6. Model search

### 6.1 APO

| Recipe | Canonical Dice |
|---|---:|
| **B4, 512×768 full width, 40 ep + SWA10 (seed 0 / 1)** | **0.85039 / 0.85049** |
| B4, 512×704, 40 ep + 20 ep lr 5e-5 | 0.84788 |
| B4, 512×704 + SWA10 | 0.84717 |
| B3, 512×704 + SWA10 | 0.84706 |
| B4 U-Net++ | 0.84716 |
| MiT-B1 (SegFormer) | 0.84681 |
| B4, 60 epochs | 0.84645 |
| B4 + scSE decoder | 0.84637 |
| B4 + Tversky 0.3/0.7 | 0.84566 |
| B3 + self-supervised ultrasound init | 0.84442 |
| B3 + FASC transfer init | 0.84432 |
| B5 | 0.84337 |
| B4, 640×880 (1.25×) | 0.84211 |
| B4 + DeepLabV3+ | 0.84053 |
| B4 + CLAHE | 0.83951 |
| Mask2Former Swin-T | 0.84835 |

The decisive change was **not** architecture or capacity: it was fixing the
training crop width from 704 to 768 so the model saw the width it was scored on
(+0.0032 Dice, 10× seed noise). B4 and B5, Tversky, CLAHE, scSE, UNet++,
SegFormer and 1.25×/1.5× resolution all landed below the 512×768 B4.

### 6.2 FASC

| Model | Dice | Note |
|---|---:|---|
| **EfficientNet-B3 U-Net, BOX labels, 512×768** | **0.45855** | best Dice |
| same recipe, `>0.5` labels | 0.38801 | 1-px lines fragment |
| ResNet-34, 512×512, weak aug | 0.3514 | historical baseline |
| EfficientNet-B3 Tversky, 384×576 | 0.2577 | selected by measurement error |
| HRNet-W18 | 0.44152 | −0.0170 vs U-Net, bootstrap CI [−0.0291, −0.0019] |
| HRNet-W18 + precision Tversky | 0.42641 | precision up, recall down |
| Mask2Former Swin-T | 0.42259 | |
| Mask2Former + foreground sampling | 0.43425 | |
| UltraSam (ViT-SAM) U1 e14 | 0.32167 | 512×768; 0.33272 at 512×512 |

Pure Dice ranking would select the BOX U-Net. Measurement-space ranking selects
the Tversky model: BOX had FL MAE 4.108 mm, Tversky had 3.748 mm on the 79
validation images it had genuinely never seen (the 3.244 mm figure often quoted
for Tversky is contaminated by 337/418 training-overlap images and must not be
used). The two rankings disagree, and the LB followed the measurement ranking.

### 6.3 UltraSam protocol comparison

B0 (EfficientNet-B3 U-Net) vs U0 (UltraSam ViT-SAM), same 1,673/418 split, seed
42, 40 epochs, shared B4 APO:

| Metric | B0 | U0 |
|---|---:|---:|
| Dice | 0.2739 | 0.2796 |
| PA proxy MAE | 2.3063° | 2.5125° |
| FL proxy MAE | 5.1869 mm | 5.8875 mm |
| Matched-segment angle MAE | 1.1984° | 1.2175° |
| Segment detection | 0.3750 | 0.3252 |
| Images with no predicted segment | 20/418 | 27/418 |

The combined PA/FL proxy difference (U0 − B0) was +0.0309 with a 95% bootstrap
CI [+0.0071, +0.0618]: UltraSam was worse on measurement, despite slightly
better Dice and recall. Deployment was not replaced. The later U1 experiment
(task-adapted UltraSam) improved Dice but still did not beat the deployed
pipeline once the geometry failure path was fixed.

---

## 7. Encoder pretraining (USFM / RadImageNet)

Frozen encoder, decoder-only probe, 5 epochs, same 210 APO validation images:

| Encoder | Init | Dice | MT MAE |
|---|---|---:|---:|
| ResNet-50 | ImageNet | 0.7959 | 0.337 mm |
| ResNet-50 | RadImageNet | 0.7929 | 0.379 mm |
| BEiT | random | 0.6693 | 1.105 mm |
| BEiT | USFM | 0.7650 | 0.337 mm |
| **EfficientNet-B4 (deployed)** | ImageNet | **0.8413** | **0.311 mm** |

USFM pretraining is real (+0.096 Dice over random init, ~1.0 mm MT), but does
not reach the deployed B4. Full 224×224 fine-tuning reached Dice 0.8135 and MT
0.278 mm (better than B4's 0.311), but the downstream FL error rose by 0.193 mm;
by the official weights this is a net +0.0017 (worse). RadImageNet had no
advantage and was dropped. USFM weights are CC-BY-NC-4.0; check the licence
before any commercial use.

Source: [`experiments/usfm_radimagenet/USFM_RADIMAGENET.md`](../experiments/usfm_radimagenet/USFM_RADIMAGENET.md).

---

## 8. What did not work, and why

### The three "local better, LB worse" submissions

| Candidate | Local change | Public LB |
|---|---|---:|
| Geometry avg | FL MAE 3.244 → 2.398 mm (`fl_mode=avg`, `pa_at=0.8`) | 0.33138 → **0.34076** |
| FL-MAE FASC | FL MAE 3.748 → 3.597 mm (clean, FL-MAE-selected FASC) | 0.33138 → **0.34237** |

Both changes were fair on the local proxy and both lost on the LB. The proxy
targets for PA/FL are generated by the same geometry and the same predicted APO,
so definition bias and APO error cancel locally. The proxy can see fascicle
noise; it cannot see the geometry definition that dominates the test score.

### Metric/protocol pitfalls

- **Dice is not a measurement proxy.** FASC Dice rose from 0.35 to 0.46 while FL
  MAE worsened from 3.75 to 4.11 mm (honest comparison).
- **`fl_factor` is a pure scale.** Local MAE is monotone in it; it is
  unidentifiable without the LB.
- **Per-image errors are not a global offset.** MT/FL column scaling probes
  (`×0.87`, `×1.13`) produced LB 0.595 and 0.605, both far worse.
- **clDice is structurally inapplicable to 1-px lines.** One `soft_erode`
  removes the entire line; `soft_open = 0`, `skel = img`, and clDice collapses
  to a differently-normalised soft Dice. All four metrics worsened and broken
  lines did not improve (66 → 65).
- **Threshold calibration, morphology, hole filling, component filtering and
  multi-scale inference** were all null or negative under controlled comparison.

### The final reported score

The participant-reported private-LB score is 0.27686 (rank 143/689). The best
retained CSV scores 0.28653. The difference is probably a later submission or a
private/public split difference; it is not independently verifiable from this
repository. Use 0.28653 when reproducibility matters.
