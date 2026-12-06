# Experiments

The experiment code is grouped by the question it answers, not by chronology.
Each folder keeps the original scripts and reports; some reports preserve the
historical server layout (`/root/UMUD`, `/data/UMUD_ultrasam`) in their
reproduction notes. Map those paths to this repository root when re-running.

| Folder | Question | Main result |
|---|---|---|
| `preprocessing/` | Does the input grid / contrast / loss change Dice? | 512×768 and BOX labels matter; contrast and loss variants are null |
| `dice_goal/` | Can APO/FASC Dice targets be met without leakage? | APO 0.8504, FASC 0.45855; five-fold APO pooled 0.82876 |
| `ultrasam_fasc/` | Does UltraSam (ViT-SAM) improve FASC? | no; U1 chain audit found the failure was the geometry fallback, not the backbone |
| `usfm_radimagenet/` | Do ultrasound/radiology encoders help APO? | USFM pretraining is real but below B4; RadImageNet is null |
| `two_model_geometry/` | Which metric, label rule and geometry are actually right? | official metric reconstruction, oracle decomposition, FL ×0.9 and run pooling |
| `fusion/` | How should models be combined? | measurement-level fusion; probability-map averaging destroys thin lines |

Related analysis:

| Folder | Question |
|---|---|
| [`../analysis/data_alignment_audit/`](../analysis/data_alignment_audit) | Is the fixed split leaking near-duplicates? |
| [`../analysis/fasc_optimization/`](../analysis/fasc_optimization) | Where does the FASC error come from, and which geometry step is LB-verified? |
| [`../analysis/brightness_baseline/`](../analysis/brightness_baseline) | How much of the signal is brightness alone? |
| [`../analysis/ultrasound_geometry_review/`](../analysis/ultrasound_geometry_review) | What does the public reference notebook actually do? |

## Order to read

1. [`../analysis/data_alignment_audit/report.md`](../analysis/data_alignment_audit/report.md) — the split.
2. [`dice_goal/final_report.md`](dice_goal/final_report.md) — the two segmentation models.
3. [`two_model_geometry/REPORT.md`](two_model_geometry/REPORT.md) — the metric/geometry review and LB-verified fixes.
4. [`ultrasam_fasc/U1_REPORT.md`](ultrasam_fasc/U1_REPORT.md) and [`../analysis/fasc_optimization/u1_chain_20261115/REPORT.md`](../analysis/fasc_optimization/u1_chain_20261115/REPORT.md) — the stage audit and the correct oracle construction.
5. [`usfm_radimagenet/USFM_RADIMAGENET.md`](usfm_radimagenet/USFM_RADIMAGENET.md) — the encoder probes.

## Running

Install the package first (`pip install -e .`) and put the data at
`umud-dataset/`. The step-by-step commands, including the intermediate arrays
and the validation probability caches, are in
[`../docs/reproduction.md`](../docs/reproduction.md).
