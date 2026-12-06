# Analysis

The analysis folders document the decisions behind the pipeline. They are not
required to run the code, but they contain the audits that make the results
believable.

| Folder | Contents |
|---|---|
| [`data_alignment_audit/`](data_alignment_audit) | split leakage audit, resampling, texture similarity, test-domain comparison |
| [`fasc_optimization/`](fasc_optimization) | metric audit, image-level error decomposition, anchor geometry, U1 chain audit, robust_v1 |
| [`brightness_baseline/`](brightness_baseline) | training-calibrated brightness baseline |
| [`ultrasound_geometry_review/`](ultrasound_geometry_review) | audit of the public reference notebook and its fork |
| [`remote_runs/`](remote_runs) | three summary files from the early input-grid/contrast/loss runs |

## A note on historical links

The reports were written during the project and link to artifacts that were
produced on the training server. Some of those artifacts — probability-map
caches, training logs, panel images, the public reference checkpoint — were
never exported. Their links are preserved to document provenance; a broken link
in a historical report means the file was not retained, not that the analysis is
missing. The retained per-image tables, split manifests, submission CSVs and
summary JSONs are the evidence used in the top-level README.

The controlled split is
[`data_alignment_audit/proposed_similarity_split_090_v2.csv`](data_alignment_audit/proposed_similarity_split_090_v2.csv).
The U1 audit is
[`fasc_optimization/u1_chain_20261115/REPORT.md`](fasc_optimization/u1_chain_20261115/REPORT.md).
