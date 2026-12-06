# fasc_optimization

Metric audit, image-level error decomposition, anchor geometry, and the
stage-by-stage U1 chain audit. The main report is [`report.md`](report.md).

## Key documents

| File | Contents |
|---|---|
| `report.md` | full FASC optimization history and the Dice/measurement mismatch |
| `apo_dice_search.md` | APO recipe search, five-fold results and the crop-width bug |
| `fasc_experiments_001.md` | FASC architecture/loss experiments |
| `borrow_results.md` | reproduction of the public reference pipeline |
| `reference_model_eval.md` | public R34 checkpoint evaluation and split overlap |
| `e2e_regression.md` | end-to-end regression notes |
| `anchor_geometry/report.md` | PA/FL/MT on the only two numeric anchors; why the anchor route is closed |
| `u1_chain_20261115/REPORT.md` | the stage audit that found the hard 4 mm threshold, unsupported PA extrapolation and unguarded sine fallback |
| `robust_v1_20261115/REPORT.md` | guarded geometry evaluated on all 418 images |

## Scripts

| File | Purpose |
|---|---|
| `error_decomposition.py` | line width, local shift, coverage, extra responses and ridge post-processing |
| `pa_proxy.py` | image-level PA proxy under several estimators |
| `label_geometry.py` | GT label geometry |
| `component_geometry.py` | per-component geometry summaries |
| `anchor_geometry/repro_anchor_geometry.py` | rerun the 003 pipeline on `IMG_00001/00002` and decompose MT |

## Data dependencies

`error_decomposition.py`, `pa_proxy.py` and `component_geometry.py` expect
FASC validation probability maps under
`analysis/fasc_optimization/remote/probabilities/` (or the path in
`FASC_PROB_DIR`). These maps are not included; generate them with
`experiments/two_model_geometry/infer_fasc_val.py`. `error_decomposition.py`
also reads `label_geometry.csv`, which is included.

The U1 chain audit reads probability maps and checkpoints from the original
UltraSam server layout; its scripts are in
[`../../experiments/ultrasam_fasc/`](../../experiments/ultrasam_fasc).

## Headline result

The audit found that U1 e22's FL regression came from the fallback branch, not
from the segmentation backbone: the valid-intersection branch improved by
−0.550 mm, the sine fallback added +0.805 mm and the constant fallback +0.186 mm,
for a net +0.441 mm. A guarded fallback alone reduced FL MAE from 5.628 to
4.839 mm, but raised PA MAE from 2.290° to 2.459°, leaving the combined proxy
unchanged (bootstrap interval crosses zero). The result is exploratory and was
not deployed.
