# UMUD — 面向测量的超声肌肉结构自动分析

[English](README.md) · [方法](docs/method.md) · [结果](docs/results.md) · [候选说明](docs/candidate_guide.md) · [复现](docs/reproduction.md)

本项目是 Kaggle **UMUD Challenge** 的代码与实验结果：从超声图像自动测量
**肌肉厚度（MT）**、**羽状角（PA）** 和 **肌束长度（FL）**。竞赛评分的是三项
物理测量误差，而不是分割重叠度：

```
score = mean( MAE_target / τ_target ),   τ = (PA 6°, FL 12 mm, MT 3 mm)     越低越好
```

仓库包含：完整的测量管线、官方指标实现、几何后处理、误差分解与数据划分审计、
模型消融实验，以及保留下来的提交文件。

---

## 主要结果

| 结果 | 数值 | 说明 |
|---|---:|---|
| **公开榜最佳（可验证文件）** | **0.28653** | 三路测量级融合 `fusion_v5_public5fold_v4.csv` |
| **公开榜最佳单模型（无融合）** | **0.31673** | B4 APO + B3 Tversky FASC + 几何修正（`fl_centreline_runmean.csv`） |
| **单模型提升** | **0.33138 → 0.31673（−4.4%）** | 两项几何修正，模型不变 |
| APO Dice | **0.8504** | canonical 512×512，210 张验证图，单折 |
| FASC Dice | **0.45855** | canonical 512×512，418 张验证图，BOX 标签 |
| MT MAE | **0.311 mm**（r = 0.974） | 210 张 APO 验证图 |
| PA 匹配段角度 MAE | **1.05–1.06°** | 418 张 FASC 验证图，接近 1 像素标注噪声下限 |

参赛者报告的最终 Private LB 为 **0.27686，排名 143/689**。对应的提交文件没有
保留在仓库中，因此仓库内**可验证、可复现**的最佳成绩是 **0.28653**。完整台账
和口径说明见 [`docs/results.md`](docs/results.md)。

---

## 三个核心发现

**1. 先还原官方指标，选型标准随之改变。**
项目早期使用代理指标 `(1/3)Σ2·MAE/mean(GT)`。官方指标是固定容差的
`mean(MAE/τ)`：PA 每度 1/18 分、FL 每毫米 1/36 分、MT 每毫米 1/9 分。也就是
说，1 mm 的厚度误差相当于 4 mm 的肌束长度误差。旧代理低估了 MT 的权重；
更关键的是，本地代理的“真值”由同一套几何生成，定义偏差在本地永远看不见。

**2. Dice 与测量误差方向不一致。**
FASC Dice **0.4586** 的模型，FL MAE 为 **4.108 mm**；Dice 只有 **0.2577** 的
Tversky 模型，FL 更低。需要注意：常被引用的 Tversky 3.244 mm 是污染值
（418 张验证图中有 337 张参与过训练），诚实值是 **3.748 mm**，仍优于高 Dice
模型。因此最终按测量空间误差选型，而不是按 Dice。

**3. PA 与 FL 的误差来源不同。**
在固定 APO、固定几何的受控条件下，把匹配段角度换成真值，PA 误差从
**1.705° 降到 1.479°**；只保留被检出的 GT 段只降到 **1.637°**。PA 主要输在
角度，不是漏段。FL 在同样的角度替换下几乎不动（**3.11 → 3.11 mm**），只在
选段 oracle 下到 3.02 mm：FL 主要输在外推链路——中心线定义、腱膜带厚度、曲线
拟合。这直接导向两项被榜单证实的几何修正：**中心线延长 ×0.9** 和
**同视频 run 内 FL 均值平滑**，合计 **−0.01465（−4.4%）**。

后续 UltraSam U1 的逐阶段审计修正了其中一部分：当每次都重新求交点、而不是
只改报告角度时，FL 对角度是有响应的（U1 e22：5.628 → 5.122 mm）。更大的结论
仍然成立——失败发生在几何外推/兜底链路，而不是分割骨干——但 oracle 的构造
方式会改变结论。两版结果都列在
[`results/oracle_decomposition.csv`](results/oracle_decomposition.csv)。

**4. 先审计划分，再相信验证集增益。**
固定划分用文件哈希、解码灰度哈希、dHash 分组和缩略图纹理相似度做了审计。
受控划分中，跨训练/验证的完全相同图像、灰度哈希、dHash≤4、纹理≥0.90 的对数
全为 0，group 和连通分量均不交叉。代码在
[`analysis/data_alignment_audit/`](analysis/data_alignment_audit/)。

---

## 管线

```mermaid
flowchart LR
    A[超声帧] --> B[APO 模型<br/>EfficientNet-B4 U-Net<br/>512×768]
    A --> C[FASC 模型<br/>EfficientNet-B3 U-Net<br/>Tversky 0.3/0.7, 384×576]
    B --> D[浅层 / 深层<br/>腱膜曲线]
    C --> E[1 像素肌束段<br/>中心、角度、长度]
    A --> F[逐图尺度<br/>标尺 OCR + 刻度列<br/>sx, sy px/mm]
    D --> G[几何]
    E --> G
    F --> G
    G --> H[MT: 内缘竖线<br/>PA: 深度拟合 @ 0.9<br/>FL: 中心线 ∩ 腱膜 × 0.9]
    H --> I[视频 run 池化<br/>dHash 分组]
    I --> J[提交文件<br/>PA / FL / MT]
    J --> K[测量级融合]
```

几何模块刻意在物理坐标中计算：所有坐标先换成毫米，因此非方形像素和截图的
非等比缩放都被显式处理。完整定义和每个默认值的依据见
[`docs/method.md`](docs/method.md)。

---

## 结果

### 榜单进展（已验证文件）

提交按“改了什么”命名，不再使用内部编号：

| 候选 | 文件 | 改动 | 公开 LB |
|---|---|---|---:|
| Baseline | `baseline_b4_b3tversky.csv` | B4 APO + B3 Tversky FASC，保持原图比例，FL 内缘 ×1.0 | 0.33138 |
| FL-centreline | `fl_centreline_x0.9.csv` | baseline + FL 中心线 ×0.9 | 0.32665 |
| FL-runmean | `fl_centreline_runmean.csv` | FL-centreline + FL 按视频 run 均值 | **0.31673** |
| PA-shrink | `fl_runmean_pa_shrink.csv` | FL-runmean + 单帧 PA 收缩 15% | 0.31672 |
| Public-R34 PA（否决） | `public_r34_pa_rejected.csv` | FL-centreline + 公开 R34 出 PA | 0.32867 |
| 三路融合 | `fusion_v5_public5fold_v4.csv` | V5 0.4 + 公开五折 0.4 + V4 0.2 | **0.28653** |

完整的主线、被否决和未提交分支见
[`docs/candidate_guide.md`](docs/candidate_guide.md)。
两项几何修正合计 **−0.01465**，没有换模型。PA 换公开 R34 被否决：它在验证集上
的 +0.17° 优势有 80.6% 训练折重叠，没有迁移到测试集。

### 验证指标

| 指标 | 数值 | n |
|---|---:|---:|
| APO Dice（canonical） | 0.8504 / 0.8505（两个 seed） | 210 |
| APO 五折池化 Dice | 0.82876 | 1048 |
| FASC Dice（canonical，BOX） | 0.45855 | 418 |
| MT MAE | 0.311 mm | 210 |
| MT Pearson r | 0.974 | 210 |
| PA 匹配段角度 MAE | 1.061° | 418 |
| FL 图级 MAE | 3.11 mm | 418 |
| FASC 段检出率 | 0.607 | 418 |

Dice 使用的是项目历史的 canonical 512×512 协议，可与 0.3514 / 0.8410 基线
比较；它不是原生 1 像素线上的 Dice（原生协议下同一模型只有 0.2888，因为
1 像素的纵向偏移就会破坏大部分重叠）。

### 模型搜索（节选）

| 任务 | 模型 | Dice |
|---|---|---:|
| APO | EfficientNet-B4 U-Net，512×768，SWA | **0.8504** |
| APO | EfficientNet-B3 U-Net，512×704，SWA | 0.8471 |
| APO | Mask2Former Swin-T | 0.8484 |
| FASC | EfficientNet-B3 U-Net，BOX 标签 | **0.4586** |
| FASC | HRNet-W18 | 0.4415 |
| FASC | Mask2Former Swin-T + 前景采样 | 0.4343 |
| FASC | UltraSam（ViT-SAM）U1 e14 | 0.3217 |
| FASC | 公开 ResNet-34 单折 | 0.3514 |

完整表格（包括失败的配方）在
[`results/model_ablation.csv`](results/model_ablation.csv) 和
[`docs/results.md`](docs/results.md)。

### 没有起作用的方向

- **按 Dice 选 FASC 模型**：Dice 更高，FL 误差更差。
- **概率图平均**：会破坏 1 像素肌束线和腱膜带厚度；融合改在测量空间完成。
- **MT/FL 全局缩放**：误差是逐图的，不是整体偏移。
- **在本地验证集上调 `fl_factor`**：预测和真值同乘，MAE 随系数线性下降，
  本地完全不可辨识，只能靠榜单校准。
- **公开 R34 替换 PA 腿**：验证集增益没有迁移。
- **clDice、距离辅助头、形态学、阈值校准**：受控比较下为零或负收益。
- **USFM / RadImageNet 编码器**：USFM 预训练有效（比随机初始化高 0.096 Dice），
  但仍低于部署的 B4；全量微调把 MT 做到 0.278 mm，却让下游 FL 恶化 0.193 mm，
  按官方权重是净亏。

---

## 仓库结构

```
umud/                         核心包：几何、尺度、分割、指标、融合、推理
  geometry.py                 PA/FL/MT 定义与 robust_v1 守卫
  scale.py                    四种设备布局的逐图 px/mm 标定
  seg.py                      SMP U-Net 推理与概率图缓存
  metrics.py                  官方 mean(MAE/τ)、分项 MAE、配对 bootstrap
  fusion.py                   测量级加权融合
  make_sub.py                 概率图 -> 提交 CSV
  infer.py                    一对 APO/FASC 模型 -> 缓存概率图

analysis/
  data_alignment_audit/       划分泄漏审计、重采样、纹理相似度
  fasc_optimization/          指标审计、误差分解、锚点几何、U1 链路审计
  brightness_baseline/        亮度基线
  ultrasound_geometry_review/ 公开参考 notebook 审查

experiments/
  preprocessing/              输入网格 / 对比度 / 细线对照实验
  dice_goal/                  分割训练、Dice 目标、HRNet 与 Mask2Former 基线
  ultrasam_fasc/              UltraSam U1、逐阶段审计、robust_v1
  usfm_radimagenet/           编码器预训练探针
  two_model_geometry/         指标/标签/几何复盘与候选构建
  fusion/                     测量级融合脚本

results/                      榜单台账、验证指标、消融表、提交 CSV、尺度表
docs/                         方法、结果、复现
notebooks/                    V4、UltraSam U1、Paper Baseline 参考 notebook
```

---

## 快速开始

```bash
git clone https://github.com/<your-account>/umud-ultrasound-measurement.git
cd umud-ultrasound-measurement
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

把数据集放到 `umud-dataset/`（保持 Kaggle 原始目录结构），模型权重放到
`checkpoints/`。然后：

```bash
# 1. 309 张测试图的概率图
umud-infer --apo checkpoints/apo_b4_fullw_e40_best.pt \
           --fasc checkpoints/fasc_b3_tversky_best.pt --tag baseline

# 2. 几何 -> submissions/baseline.csv
umud-build baseline maps=baseline

# 3. 可选：对真值 CSV 评分，或做测量级融合
umud-score submissions/baseline.csv ground_truth.csv
umud-fuse --out submissions/fused.csv submissions/a.csv:0.4 submissions/b.csv:0.4 submissions/c.csv:0.2
```

没有权重时，从 [`docs/reproduction.md`](docs/reproduction.md) 开始，在受控划分上
重训两个模型。

---

## 包含与不包含

**包含：** 全部管线与实验代码、受控划分清单、保留的提交 CSV、逐图尺度表、
结果表、审计报告和参考 notebook。

**不包含：** 约 6 GB 图像数据集、模型权重、概率图缓存，以及 0.28653 融合所用的
V5/V4 权重。融合后的 CSV 已保留，可以直接提交验证成绩，但无法从原始数据完整
重建该集成。原因和重训路径见 [`docs/reproduction.md`](docs/reproduction.md)。

---

## 局限

- 多数受控比较是**单折、单 seed**，验证集反复用于选轮；小于约 0.01 Dice 的
  差异应视为噪声。
- 只有**两张测试图**有数值真值（`IMG_00001/00002`，同一段视频）；它们可以否决
  明显变差的改动，但不能给候选排序。
- 几何默认值里有一个**榜单校准**常数（FL ×0.9），没有在独立物理测量上验证。
- 这是 309 张测试图上的竞赛结果，**不是临床验证**，也不构成诊断有效性证据。
- 最终 Private LB 0.27686（143/689）是参赛者报告值；仓库内可复现的最佳成绩是
  0.28653。

---

## 许可

代码以 [MIT License](LICENSE) 发布。使用时请引用本仓库（见
[`CITATION.cff`](CITATION.cff)）。

数据集和公开参考 notebook 归 UMUD Challenge 组织方及各自作者所有，本仓库不再
分发。
