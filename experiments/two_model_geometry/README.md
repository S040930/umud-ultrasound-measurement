# two_model_geometry

Metric, label and geometry review; the controlled validation analyses; and the
two-model submission builder. The full report is [`REPORT.md`](REPORT.md).

## Conclusions

- The official score is `mean(MAE/τ)`, τ = 6° / 12 mm / 3 mm; the project's old
  `(1/3)Σ2·MAE/mean(GT)` proxy misweighted the three targets.
- Models are at the 1-pixel label-noise floor: matched-segment PA error
  1.05–1.08° across three very different FASC models.
- PA error is angle-dominated; FL error is extrapolation-dominated. The latter
  conclusion needs the corrected oracle construction (see `val_segment_gap.py`
  versus `../ultrasam_fasc/audit_oracles.py`).
- The only LB-verified geometry steps are FL centreline ×0.9 (007) and FL
  run-mean pooling (011); together they moved 003 from 0.33138 to 0.31673.
- PA model replacement (public R34) and single-frame PA shrinkage did not help.

## Scripts

| File | Purpose |
|---|---|
| `infer_pair.py` | one APO + one FASC checkpoint over the 309 test images -> `cache/<tag>/` |
| `infer_fasc_val.py` | one FASC checkpoint over the 418 validation images -> `valmaps/<name>/` |
| `build_apo_val_maps.py` | regenerate the shared APO maps for the validation analyses |
| `build_two_model.py` | combine APO / PA / FL sources into a submission without averaging |
| `test_geometry_variants.py` | test-set geometry definition comparison |
| `val_proxy.py` | controlled PA/FL proxy on the 418 validation images |
| `val_segment_gap.py` | segment detection/angle and PA/FL oracle decomposition |
| `val_fl_rules.py` | FL segment-selection rules |
| `val_mt_b4.py` | B4 APO MT against the 210 APO validation images |
| `fl_selection_study.py` | FL rule study shared by `val_fl_rules.py` |
| `geom_ref.py` | public reference geometry |

## Reproduction

The full step-by-step commands are in
[`../../docs/reproduction.md`](../../docs/reproduction.md). In short:

```bash
python experiments/two_model_geometry/build_apo_val_maps.py --ckpt <apo.pt>
python experiments/two_model_geometry/infer_fasc_val.py --ckpt <fasc.pt> --name tversky
python experiments/two_model_geometry/val_proxy.py --models tversky box
python experiments/two_model_geometry/val_segment_gap.py
```

`build_two_model.py` uses `cache/scale_test.csv` and `cache/video_runs.npy`;
both are created by the first `umud-build` run or can be seeded from
`results/scale_test.csv`.

## Boundaries

- Only two test frames have numeric ground truth, and they are from the same
  video; the anchor score can veto a bad change but cannot rank candidates.
- The consensus error is the per-image median of five non-project submissions,
  not truth; it has a Spearman of 0.80 with known LB scores.
- The public R34 PA advantage has 80.6% training-fold overlap; submission 008
  showed it did not transfer.
