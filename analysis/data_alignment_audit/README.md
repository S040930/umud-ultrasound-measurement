# data_alignment_audit

Split leakage audit, image/mask resampling analysis, texture similarity and test
domain comparison. The main report is [`report.md`](report.md).

## Reports

| File | Contents |
|---|---|
| `report.md` | image/mask dimension inventory and validation overlays |
| `resampling_findings.md` | label resampling, split composition and the controlled protocol |
| `grid_options_report.md` | candidate input-grid sensitivity |
| `texture_alignment_report.md` | validation-label texture alignment and flagged samples |
| `split_similarity_report.md` | cross-split similarity audit and the exploratory split |
| `test_domain_report.md` | descriptive test-image comparison and validation-fold selection |
| `fasc_diagnosis.md` | FASC vs APO label-shift sensitivity and controlled improvement experiments |

## Split

`proposed_similarity_split_090_v2.csv` is the controlled split used by every
model experiment: FASC 1,673 train / 418 validation; APO 838 / 210. Its SHA-256
is `4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4`.
Cross-split counts are zero for exact file hashes, decoded-gray hashes, dHash
pairs ≤ 4 and texture pairs ≥ 0.90; `group_id` and `component_id` are disjoint.

## Scripts

| File | Purpose |
|---|---|
| `audit.py` | image/mask dimension inventory and panels |
| `mask_resampling.py` | resampling comparison |
| `grid_options.py` | input-grid sensitivity |
| `texture_alignment.py` | texture similarity curves |
| `cross_split_similarity.py` | dHash/texture cross-split pairs |
| `propose_similarity_split.py` | build the group-disjoint split |
| `test_domain_similarity.py` | test-vs-train domain comparison |
| `shift_sensitivity.py` | 1-px shift sensitivity |
| `alignment_panels.py`, `visualize_resampling.py` | figures |

The scripts read the joint-split manifest at
`notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv`, which is
included, and import shared helpers from `experiments/preprocessing/run.py`.
