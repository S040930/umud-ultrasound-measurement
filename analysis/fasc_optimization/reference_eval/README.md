# reference_eval

Per-image and per-group evaluation of the public reference checkpoints on the
controlled split. `summary.json`, `validation_per_image.csv` and
`validation_per_group.csv` are retained. The `probabilities/` directory held the
public model probability maps; it was not exported and is not included here.

The public checkpoints are also not included. The evaluation script is
`experiments/reference_pipeline/eval_reference_fasc.py`.
