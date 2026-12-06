# USFM and RadImageNet probes

Controlled encoder-pretraining comparison for the APO segmentation leg. The full
report is [`USFM_RADIMAGENET.md`](USFM_RADIMAGENET.md).

| Script | Purpose |
|---|---|
| `probe_apo.py` | frozen-encoder, decoder-only probe for ResNet-50 / BEiT |
| `finetune_usfm.py` | full 224×224 USFM fine-tune |
| `eval_apo_downstream.py` | APO map swap: downstream PA/FL/MT on the 418 FASC validation images |
| `eval_b4_reference.py` | B4 APO reference on the same 210 APO images |

Results (canonical 512×512 Dice / MT MAE on 210 APO validation images):

| Encoder | Init | Dice | MT MAE |
|---|---|---:|---:|
| ResNet-50 | ImageNet | 0.7959 | 0.337 mm |
| ResNet-50 | RadImageNet | 0.7929 | 0.379 mm |
| BEiT | random | 0.6693 | 1.105 mm |
| BEiT | USFM | 0.7650 | 0.337 mm |
| EfficientNet-B4 (deployed) | ImageNet | **0.8413** | **0.311 mm** |

USFM pretraining is real (+0.096 Dice over random init), but below the deployed
B4. Full fine-tuning improved MT (0.278 mm) but degraded downstream FL by
0.193 mm, a net loss under the official weights. RadImageNet had no advantage.
USFM weights are CC-BY-NC-4.0; check the licence before commercial use.

The checkpoints and probe outputs are not included; `probe_*.json` retains the
recorded metrics.
