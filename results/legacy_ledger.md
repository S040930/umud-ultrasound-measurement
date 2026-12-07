# 提交文件（历史台账）

> Legacy filenames. The public repository now uses descriptive names;
> see [`../docs/candidate_guide.md`](../docs/candidate_guide.md#legacy-mapping)
> for the old → new mapping. This file is retained for provenance.


本机只留五个，服务器 `/root/UMUD/submissions/` 有全部 17 个历史文件。

## 已核实的文件名 → LB

映射来自 `analysis/fasc_optimization/borrow_summary.json` 和 `repro_public_analysis.md`，不是推测。

| 文件 | 构成 | LB |
|---|---|---:|
| `submission_3way_ens_001.csv` | V5 0.4 + 公开五折 0.4 + V4 0.2 | **0.28653** |
| `submission_4way_ens_001.csv` | V5 + (单折/五折各半) + V4 | 0.28829 |
| `submission_repro_own_001.csv` | 自训单折 + 自训五折（复刻两路） | 0.30414 |
| `submission_3way_v4v5ref_001.csv` | V5 + 公开单折 + V4 | 0.30835 |
| `submission_ref_single_001.csv` | 公开单折单路 | 0.33515 |
| `submission_repro_own_ens_001.csv` | 自训五折单路 | 0.36105 |
| `submission_repro_own_single_001.csv` | 自训单折单路 | 0.37560 |
| `submission_repro_public_ens_001.csv` | 公开五折单路 | 0.3806 |
| `submission_own_ens_001.csv` | 自训五折单路（早期构建脚本，与上面两个不通用） | 0.40106 |

参考 notebook 原版成绩 0.30652 和 50/50 融合 0.30879 有分数，**但没有记到具体文件名**，不要往上套。

## 未核实 LB 的文件

`submission_2way_ens_001.csv`（V5 0.5 + 五折 0.5）、`submission_2way_own_eq_001.csv`、`submission_3way_own_eq_001.csv`、`submission_3way_own_221_001.csv`、`submission_3way_ens_w50_001.csv`（V5 0.4 + 五折 0.5 + V4 0.1）、`submission_avg_texture_001.csv`、`submission_avg_texture_v5fl_001.csv`、`submission_avg_texture_ref75_001.csv`、`submission_avg_v5_ref_001.csv`、`submission_v5_texture_001.csv`、`ref_ens_tex25_g4.csv`、`ref_full_tex25_g4.csv`。

这些是融合权重和纹理项的实验产物，没有留下对应分数的记录。

## 对应的模型

见 [models_layout.md](../analysis/fasc_optimization/models_layout.md)。

## 2026-11-14 新增：几何/双模型候选

| 文件 | 构成 | LB |
|---|---|---:|
| **`submission_ours_flrefpool_011.csv`** | **007 + FL run 均值平滑** | **0.31673** |
| **`submission_ours_pashrink_pool_012.csv`** | **011 + 单帧 PA 收缩 15%** | **0.31672（与 011 实质并列）** |
| `submission_ours_flref_007.csv` | 003 + FL 改为中心线 ×0.9 | 0.32665 |
| `submission_ours_two_model_008.csv` | 007 + 公开 R34 出 PA + 单帧 PA 收缩 + FL run 平滑 | 0.32867 |
| `submission_ours_two_model_009.csv` | 007 + 公开 R34 PA（008 的失败方向） | 未提交；不建议 |
| `submission_ours_pashrink_010.csv` | 007 + 单帧 PA 收缩 | 未提交；已被 012 取代 |

003（0.33138）→ 007（0.32665）下降 **0.00473**：FL 的 ×0.9 定义有效。  
007 → 011（0.31673）再降 **0.00992**：同一视频 run 内 FL 均值平滑有效，且没有融合。  
012（0.31672）只比 011 低 **0.00001**：PA 单帧收缩是中性改动。  
008 相对 007 上升 **0.00202**：公开 R34 替换 PA 腿的方向被否决。  
详细分析见 [experiments/two_model_geometry/REPORT.md](../experiments/two_model_geometry/REPORT.md)。
