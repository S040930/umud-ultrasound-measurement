# Measurement-level fusion

The competition scores PA, FL and MT, so fusion is done on those three
measurements. Probability-map averaging is deliberately avoided: it blurs the
1-pixel fascicle lines and the aponeurosis band thickness that the geometry
depends on.

| Script | Purpose |
|---|---|
| `fuse_multi.py` | weighted fusion of any number of submission CSVs |
| `fuse_submissions.py` | two-way weighted fusion with an explicit weight |

Both scripts validate that the `image_id` sets match, clip to the competition
ranges and write a submission CSV. The maintained version is
[`umud/fusion.py`](../../umud/fusion.py), exposed as `umud-fuse`.

```bash
python experiments/fusion/fuse_multi.py --out fused.csv \
  a.csv:0.4 b.csv:0.4 c.csv:0.2

# equivalent
umud-fuse --out fused.csv a.csv:0.4 b.csv:0.4 c.csv:0.2
```

The retained best artifact is
[`results/submissions/fusion_v5_public5fold_v4.csv`](../../results/submissions/fusion_v5_public5fold_v4.csv)
(public LB 0.28653, V5 0.4 + public 5-fold 0.4 + V4 0.2). The component weights
for V5/V4 are not in this repository, but the fused CSV can be submitted
directly.
