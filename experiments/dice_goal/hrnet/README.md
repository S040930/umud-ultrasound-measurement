# Fasc HRNet-W18 baseline

Linux x86_64, Python 3.10, PyTorch 2.4.1 CUDA 12.1, RTX GPU. Exact runtime package versions are in requirements-prod.txt; inherited CUDA libraries and driver must be compatible. Weights: `timm/hrnet_w18.ms_in1k` revision `8eba8351aef354890f4b6a260df1a2c014798cbd`, model.safetensors SHA-256 `357e0f9eeff80b2b4fd85908295a1a28ca9448e590f4e1a3483d4ba4b90c75a7`. Each image and label is streamed; validated similarity090_v2 manifest paths resolve relative to `--root`. Provide model weights with `--weights`; the command checks every input hash before training.

`run.py --mode smoke` runs one training update plus complete grid and canonical validation. `--mode train` trains 40 epochs and saves config, best/last checkpoint, grid history and canonical per-image evaluation. `--mode eval --checkpoint <best.pt>` reloads the checkpoint independently. Selection is 512x768 grid Dice; canonical inference uses a 512x512 input, probability >0.5 and per-image Dice smoothing 1. No TTA or ensemble. Optimizer AdamW, max LR 3e-4, OneCycle, seed 0, effective batch 8. Four loader workers stream inputs. 2D mask diagnostics are performed separately by diagnose.py.

Resource planning: data reside on disk, model weights 86 MB; allocate at least 10 GiB free for environment and checkpoints and 16 GiB RAM, then measure hardware before a run. On the 4080 SUPER, batch-8 smoke GPU allocated peak 3.25 GiB, main-process RSS 1.86 GiB and full grid plus canonical checks took under a minute. Full training costs more than 5 minutes; epoch time, GPU allocated peak and main-process RSS are recorded in history.jsonl, and the server's time -v log retains the process resource profile. Values exclude worker memory and other processes; storage and runtime vary with system load.

本次 40 轮结果、逐图配对与复评数值波动见 [results/report.md](results/report.md)。

`--precision-tversky` 替换 soft Dice 为 Tversky（FP 0.7 / FN 0.3），保留 BCE；40 轮对照结果及几何分析见 [precision_report.md](results/precision_report.md)。
