# Results

Machine-readable result tables and the retained submission artifacts. The
narrative and caveats are in [`docs/results.md`](../docs/results.md).

| File | Contents |
|---|---|
| `leaderboard.csv` | verified submission ledger: recipe, public LB, evidence |
| [`../docs/candidate_guide.md`](../docs/candidate_guide.md) | descriptive candidate names and the full lineage |
| `validation_metrics.csv` | APO/FASC Dice, MT/PA/FL validation errors |
| `geometry_ablation.csv` | 003 → 007 → 011 → 012, the two-model 008 and the public reference |
| `oracle_decomposition.csv` | PA/FL error attribution, first version and corrected U1 audit |
| `model_ablation.csv` | APO/FASC architecture and recipe search |
| `usfm_pretraining.csv` | frozen-encoder USFM / RadImageNet probe |
| `scale_test.csv` | per-image `sx`, `sy` (px/mm), layout and OCR fields for the 309 test frames |
| `submissions/` | retained submission CSVs, one row per test image |

## Provenance

The public-LB numbers come from the submission ledger in
[`legacy_ledger.md`](legacy_ledger.md) of the original project and
from the server export. The CSVs in `submissions/` are byte copies of the
retained files; each is about 11 KB and has 309 rows with columns
`image_id,pa_deg,fl_mm,mt_mm`.

`results/submissions/fusion_v5_public5fold_v4.csv` is the best **verified**
artifact (public LB 0.28653). The participant-reported final private score is
0.27686 (rank 143/689); that CSV is not retained and is not in this directory.

## What the numbers mean

- LB scores are competition results on 309 test frames; they are not
  clinical measurements.
- Validation Dice uses the canonical 512×512 protocol (see
  [`docs/method.md`](../docs/method.md#8-dice-protocols)), not native 1-px-line
  Dice.
- `geometry_ablation.csv` includes a `consensus_error` and an `anchor_score`
  column. The consensus is the per-image median of five non-project
  submissions (Spearman 0.80 with known LB); the anchor is the two-frame numeric
  ground truth. Neither is a substitute for the leaderboard.

## Reproducing a table

Each row in `leaderboard.csv` corresponds to a file in `submissions/`. To check
the submission format:

```python
import pandas as pd
df = pd.read_csv("results/submissions/fl_centreline_runmean.csv")
assert len(df) == 309 and df.image_id.is_unique
assert df[["pa_deg", "fl_mm", "mt_mm"]].notna().all().all()
```

To rebuild a candidate from cached probability maps, see
[`docs/reproduction.md`](../docs/reproduction.md).
