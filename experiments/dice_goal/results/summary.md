# Run summary (canonical 512×512 Dice, clean similarity090 v2 val)

| run | task | input / crops | epochs | best epoch | canonical Dice |
|---|---|---|---:|---:|---:|
| fasc_05_native_e40 | fasc | 512×768, 448×672 | 40 | 22 | 0.3880 |
| fasc_box_native_e40 | fasc | 512×768 BOX, 448×672 | 40 | 20 | **0.4585** |
| apo_box_native_e40 | apo | 512×768 BOX, 448×672 | 40 | 30 | 0.8383 |
| apo_fullheight_e40 | apo | 512×768 BOX, 512×704 | 40 | 28 | 0.8432 |
| apo_960_e30 | apo | 640×960 BOX, 640×880 | 30 | 24 | 0.8413 |
| apo_960_strong_e40 | apo | 640×960 BOX, strong aug | 40 | 9 (stopped) | 0.8156 |
| apo_b4_swa_e40 | apo | 512×704 BOX, B4 + SWA | 40 | 31 | 0.8472 |
| apo_b4_cont20 | apo | 512×704 B4, low-lr continuation | 20 | 1 | **0.8479** |
| apo_b4_cont2 | apo | second low-lr continuation | 20 | 1 (stopped) | 0.8469 |
| apo_b4_960_ft20 | apo | 640×960 B4 fine-tune | 20 | 3 (stopped) | 0.8429 |
| apo_b4_960_e30 | apo | 640×960 B4 from scratch + SWA | 30 | 21 | 0.8421 |
| apo_b4_e60 | apo | 512×704 B4, 60-epoch schedule | 60 | 7 (stopped) | 0.8230 |
| apo_b5_e40 | apo | 512×704 B5 + SWA | 40 | 21 | 0.8434 |
| apo_b4_seed1_e40 | apo | 512×704 B4, seed 1 + SWA | 40 | 27 | 0.8476 |
| apo_b4_tversky_e40 | apo | 512×704 B4, Tversky 0.3/0.7 + SWA | 40 | 28 | 0.8457 |
| apo_b4_clahe_e40 | apo | 512×704 B4, CLAHE + SWA | 40 | 20 | 0.8395 |
| apo_b4_scse_e40 | apo | 512×704 B4, scSE decoder + SWA | 40 | 31 | 0.8464 |
| apo_b4_unetpp_e40 | apo | 512×704 B4, UNet++ decoder + SWA | 40 | 26 | 0.8472 |
| apo_mit_b1_e40 | apo | 512×704 MiT-B1 (SegFormer) + SWA | 40 | 37 | 0.8468 |
| apo_b4_e60full | apo | 512×704 B4, full 60-epoch OneCycle + SWA 15 | 60 | 35 | 0.8465 |

FASC primary inference: input at the canonical 512×512 grid (fully
convolutional), threshold 0.5, no TTA. Same checkpoint at 512×768 input and
probability resize: 0.4335 (ep14) / about 0.44 at ep20.

APO primary inference: 512×704 input (probability resized to 512×512),
threshold 0.5, no TTA. Direct 512 input is worse (0.8303). Per-source input
scaling (640×880) is worse on every source group. Post-processing checked and
rejected: resize interpolation (+0.00002), size-limited hole filling
(+0.00002), morphological open/close (-0.00005), component filtering
(+0.0001), threshold scan (flat).

Final verification (`verify_goal.py`, re-runs the leak audit): Fasc 0.45855,
Apo 0.84788; Apo target (0.85) not met, 0.0021 short.

Leakage audit: all cross counts 0 (exact file, decoded gray, dHash ≤4,
texture ≥0.90, group, component).
