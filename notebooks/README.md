# Reference notebooks

These are the original exploratory notebooks, kept for provenance. They are not
required to run the pipeline; the maintained code is in [`../umud/`](../umud)
and [`../experiments/`](../experiments).

| Notebook | What it does |
|---|---|
| `V4/V4_model_and_physics.ipynb` | Independent APO/FASC U-Nets, physical geometry, validation and submission |
| `UltraSam/UltraSam_FASC_U1.ipynb` | Task-adapted UltraSam FASC: residual decoder, last-eight-block differential fine-tuning, geometry-aware checkpoint selection |
| `Paper_Baseline/Paper_Baseline.ipynb` | Paper-shaped 12-layer CNN–Transformer FASC baseline |

The notebooks retain their original Chinese cells and server-oriented paths.
The V4 notebook expects the dataset under `umud-dataset/` and writes to
`notebooks/V4/runs/`. The UltraSam notebook expects the U1 training code under
`experiments/ultrasam_fasc/` and the server run layout.

V5 (hybrid CNN–Transformer FASC) is not included; its weights were lost with the
old server and the notebook is a separate 6.9 MB package. The 0.28653 fusion CSV
is retained in `results/submissions/`, so the score can still be verified.
