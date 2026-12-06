# brightness baseline

A training-calibrated brightness-only baseline for APO and FASC, used to check
how much of the measurement signal can be explained without segmentation.
`run.py` fits the baseline; `report.md` gives the held-out error; the two JPEGs
are validation panels. The headline is that brightness alone is far below the
segmentation pipeline, so the gains are not an illumination artefact.
