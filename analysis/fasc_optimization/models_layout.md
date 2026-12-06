# 服务器模型目录：版本对照

服务器 `/root/UMUD/models/`。每个叶子目录结构统一：`<run>/checkpoints/*.pt`。  
2026-11-11 清理后只保留**公开权重**和**自己复刻的**两大类，共 34 个 `.pt`、3.1 GB。

| 目录 | 是什么 | 标签阈值 | 配方 | 模型数 |
|---|---|---|---|---:|
| `public/r34_single_025` | 公开单折权重（Kaggle `archive-2`） | 0.25 | 原版，best ckpt | 2 |
| `public/r34_ens5_050` | 公开五折权重（Kaggle `archive-3`） | 0.50 | 原版，final ckpt | 10 |
| `r34/single_025` | 自训单折 | 0.25 | archive-2 配方，30 epoch，best ckpt | 2 |
| `r34/ens5_025` | 自训五折 | 0.25 | archive-2 配方，五折 | 10 |
| `r34/ens5_050` | 自训五折 | 0.50 | archive-3 配方，15 epoch，final ckpt | 10 |

**命名规则**：`折数_标签阈值`。`single` = 单折，`ens5` = 五折；`025`/`050` 是标签栅格化阈值。

## 软链接

| 引用方 | 链接 |
|---|---|
| `refnb/checkpoints` | → `models/public/r34_single_025/checkpoints` |
| `refnb/checkpoints_ens` | → `models/public/r34_ens5_050/checkpoints` |
| `refnb_own/checkpoints_ens` | → `models/r34/ens5_050/checkpoints` |
| `/root/UMUD/ensemble_r34` | → `models/public/r34_ens5_050/checkpoints` |
| `/root/UMUD/own_single` | → `models/r34/single_025` |
| `/root/UMUD/own_ens` | → `models/r34/ens5_025` |
| `/root/UMUD/own_ens05` | → `models/r34/ens5_050` |

已全部验证可加载：`seg._model_sets("test")` → 1+1，`("test_ens")` → 5+5。

## 提交文件对应的模型

| 提交 | 模型 | LB |
|---|---|---:|
| `submission_3way_ens_001.csv` | V5 + `public/r34_ens5_050` + V4 | 0.28653 |
| `submission_repro_own_001.csv` | `r34/single_025` + `r34/ens5_050` | 0.30414 |
| `submission_repro_own_ens_001.csv` | `r34/ens5_050` | 0.36105 |
| `submission_repro_own_single_001.csv` | `r34/single_025` | 0.37560 |
| `submission_repro_public_ens_001.csv` | `public/r34_ens5_050` | 0.3806 |

## 2026-11-11 删除的实验权重

按「保留自己复刻的和公开的」清掉，权重不可恢复；结论都留在 `fasc_optimization/` 的文档里。

| 删除的目录 | 是什么 | 结论落在哪 |
|---|---|---|
| `b3/single_050_e15` | EfficientNet-B3 单折 15 epoch | `enc_b3_001.md` §1–2 |
| `b3/single_050_e30` | EfficientNet-B3 单折 30 epoch | `enc_b3_001.md` §2.1 |
| `r34/cldice_w05` | clDice 损失，w=0.5 | `fasc_experiments_001.md` §1（结构性不适用） |
| `r34/distaux_w03` | 距离辅助头，w=0.3 | `fasc_experiments_001.md` §2（断线 66→47，净收益 0.026 mm） |
| `archive/e3` | V4/V5 时代的 e3 训练实验 | `e3_results.md` |

对应软链接 `enc_b3`、`enc_b3b`、`loss_cld`、`loss_aux`、`runs`、`refnb_own/checkpoints_enc_b3` 一并删掉。脚本 `train_ref_enc.py`、`val_fasc.py`、`val_enc.py` 里仍留着 B3 的路径，再跑会报文件不存在——代码没删，只是没有权重了。
