# 提交候选说明：从 baseline 到 FL run-mean

> English summary: the submission artifacts now use **descriptive names**
> instead of internal candidate numbers. The main line is
> **baseline → FL-centreline → FL-runmean → PA-shrink**: `baseline` is the
> single-model reference, `FL-centreline` adds the FL centreline ×0.9 fix,
> `FL-runmean` adds FL run-mean pooling, and `PA-shrink` adds a neutral
> single-frame PA shrink. The rejected branches are `geometry-avg`,
> `FL-MAE-FASC` and `public-R34-PA`. A legacy ID mapping is kept at the end
> for provenance.

---

## 1. 命名规则

公开仓库里的提交文件按“改了什么”命名，而不是按内部编号：

| 文件 | 含义 |
|---|---|
| `baseline_b4_b3tversky.csv` | 基线单模型 |
| `fl_centreline_x0.9.csv` | 基线 + FL 中心线 ×0.9 |
| `fl_centreline_runmean.csv` | 上一版 + FL 按视频 run 均值 |
| `fl_runmean_pa_shrink.csv` | 上一版 + 单帧 PA 收缩 15% |
| `geometry_avg_pa08_rejected.csv` | 几何参数“本地更优”但 LB 更差（否决） |
| `fasc_flmae_rejected.csv` | 按 FL MAE 选 FASC，但 LB 更差（否决） |
| `public_r34_pa_rejected.csv` | 公开 R34 出 PA，但 LB 更差（否决） |
| `first_square_fasc.csv` | 首版，FASC 方形输入 |
| `fusion_v5_public5fold_v4.csv` | 三路测量级融合（最佳已验证成绩） |

每个文件都是完整的 309 行提交（`image_id,pa_deg,fl_mm,mt_mm`）。
文件名描述的是“这一版的改动”，不是模型名；模型名是
`apo_b4_fullw_e40`、`single_050_e40_tversky` 这类检查点标识。

---

## 2. 主线

```mermaid
flowchart TD
    A[first version<br/>FASC 方形输入 + Dice 模型<br/>LB 0.40519]
    B[aspect fix trial<br/>保比例输入<br/>LB 未记录]
    C[baseline<br/>B4 APO + B3 Tversky FASC<br/>FL 内缘 ×1.0<br/>LB 0.33138]
    D[geometry avg<br/>+ fl_mode=avg + pa_at=0.8<br/>LB 0.34076]
    E[FL-MAE FASC<br/>按 FL MAE 选 FASC<br/>LB 0.34237]
    F[FL centreline<br/>FL 中心线 ×0.9<br/>LB 0.32665]
    G[public R34 PA<br/>+ 公开 R34 出 PA + PA 收缩 + FL run 平滑<br/>LB 0.32867]
    H[FL centreline + run-mean<br/>+ FL run 均值平滑<br/>LB 0.31673]
    I[FL run-mean + PA shrink<br/>+ 单帧 PA 收缩 15%<br/>LB 0.31672]

    A --> B --> C
    C --> D
    C --> E
    C --> F
    F --> G
    F --> H
    H --> I
```

读法：

- **baseline** 是参照点，已经包含“保比例输入”和“Tversky FASC”。
- **FL-centreline** 是第一个被 LB 证实的几何修正，只改 FL 定义。
- **FL-runmean** 是单模型/无融合的最好版本，只加 FL 的 run 均值平滑。
- **PA-shrink** 与上一版实质并列，差 0.00001，属于噪声。
- **geometry-avg / FL-MAE FASC / public-R34 PA** 是被 LB 否决的分支。

---

## 3. 逐项说明

### baseline — 基线（LB 0.33138）

- 文件：`baseline_b4_b3tversky.csv`
- APO：EfficientNet-B4 U-Net，512×768 全宽，40 轮 + SWA10。
- FASC：EfficientNet-B3 U-Net，384×576，Tversky（α=0.3，β=0.7），40 轮。
- 几何：PA depth fit @ 0.9；FL 内缘延长 ×1.0；MT 内缘竖线。
- 后处理：PA 按视频 run 池化；FL 不池化。
- 结果：PA 16.32°，FL 86.11 mm，MT 21.49 mm；LB **0.33138**。
- 注意：Tversky FASC 在本地验证集上的 3.244 mm FL MAE 是污染值（418 张里
  337 张训练过），诚实值是 3.748 mm。LB 不受影响，因为测试集两个模型都没见过。

### FL-centreline — FL 中心线 ×0.9（LB 0.32665）

- 文件：`fl_centreline_x0.9.csv`
- 改动：baseline 只改 FL 定义，`extend_inner ×1.0` → `extend_centre ×0.9`。
- 动机：公开 notebook 的 LB 证据显示中心线 ×0.9 有效；内缘定义只去掉约 6%
  的带宽，深部插入处角度变陡的问题没有处理。
- 结果：FL 均值 86.11 → **82.65 mm**；run 内 FL 标准差 3.34 → **2.61 mm**；
  PA/MT 不变。
- LB：0.33138 → **0.32665**，改善 **0.00473**。
- 意义：第一个被 LB 证实、且只改一个变量的几何修正，同时降低偏差和方差。

### FL-centreline + run-mean — FL run 均值（LB 0.31673）

- 文件：`fl_centreline_runmean.csv`
- 改动：上一版 + 同一视频 run 内 FL 取均值（PA 仍按 run 池化）。
- 动机：同一 run 的解剖结构是静态的，FL 的帧间抖动是几何噪声。
- 结果：run 内 FL 标准差 2.61 → **0**；FL 均值保持 82.65 mm；PA/MT 不变。
- LB：0.32665 → **0.31673**，改善 **0.00992**。
- 意义：项目里单项收益最大的后处理。本地共识只预测了约 0.001–0.002，
  严重低估了方差平滑的收益。
- 结论：**单模型、无融合的最好版本**。

### FL run-mean + PA shrink — 单帧 PA 收缩（LB 0.31672）

- 文件：`fl_runmean_pa_shrink.csv`
- 改动：上一版 + 对单帧 run 的 PA 做 `0.85·fit + 0.15·median` 收缩。
- 理由：单帧图的深度拟合噪声较大；验证集上四个模型的 PA 误差都下降。
- 结果：PA 均值 16.32 → 16.24°；LB 0.31673 → **0.31672**，差 0.00001。
- 结论：中性改动，落在噪声内；与上一版实质并列。

### geometry avg — 几何参数“本地更优”（LB 0.34076，否决）

- 文件：`geometry_avg_pa08_rejected.csv`
- 改动：baseline + `fl_mode=avg` + `pa_at=0.8`（两处几何同时改）。
- 本地：FL MAE 3.244 → **2.398 mm**，PA MAE 1.60 → **1.31°**。
- LB：0.33138 → **0.34076**，反而差 0.00938。
- 结论：本地几何验证指标不能排序 LB；两处改动同时发生，也无法归因到单个参数。
- 附加陷阱：`fl_factor` 是纯缩放，预测和真值同乘，MAE 随它线性下降，
  本地完全不可辨识。

### FL-MAE FASC — 按 FL MAE 选模型（LB 0.34237，否决）

- 文件：`fasc_flmae_rejected.csv`
- 改动：baseline 只换 FASC 模型，换成按 FL MAE 选轮次的 `fasc_flmae_e40`。
- 本地：干净口径 FL MAE **3.597 mm**，优于 Tversky 的诚实值 3.748 mm。
- LB：0.33138 → **0.34237**，差 0.01099。
- 结论：最干净的“本地更好、LB 更差”反例——只换一个模型，本地比较公平，
  方向仍然相反。说明本地 FL MAE 不能预测排行榜。

### public R34 PA — 公开 R34 出 PA（LB 0.32867，否决）

- 文件：`public_r34_pa_rejected.csv`
- 改动：FL-centreline + 公开 R34 作为 PA 腿 + 单帧 PA 收缩 0.85 + FL run 均值。
- 本地：公开 R34 的受控 PA 误差 1.532°，优于 Tversky 的 1.705°；
  共识误差也从 0.278 降到 0.270。
- LB：0.32665 → **0.32867**，差 0.00202。
- 结论：公开 R34 的 PA 优势有 80.6% 验证图落在它自己的训练折内，是乐观上界；
  优势没有迁移到测试集。这个候选同时改了 PA 腿、PA 收缩和 FL 池化，
  不是单变量实验，但 PA 腿是最可疑的损失来源。
- 教训：PA 候选必须靠 LB 裁决，不能用本地共识排序。

### 早期候选与未提交分支

| 文件 | 说明 | LB |
|---|---|---:|
| `first_square_fasc.csv` | 首版，FASC 方形 512×512 输入 + Dice 模型 | 0.40519 |
| `aspect_fix_trial.csv` | 保比例输入修正的中间试验 | 未记录 |
| `old_apo_control.csv` | 旧 R34 APO 对照 | 未记录 |
| `public_r34_pa_not_submitted.csv` | FL-centreline + 公开 R34 PA，未提交 | — |
| `pa_shrink_not_submitted.csv` | FL-centreline + 单帧 PA 收缩，未提交，被 PA-shrink 取代 | — |

`public_r34_pa_not_submitted.csv` 和 `pa_shrink_not_submitted.csv` 没有保留在
`results/submissions/`（它们从未提交）；这里只记录分支关系。

---

## 4. 三条改动轴

这些候选混合了三类改动：

| 轴 | 例子 | 可归因性 |
|---|---|---|
| 模型 | FL-MAE FASC 换 FASC；public-R34 PA 换 PA 腿；old-APO 换 APO | 换模型通常是大改动，需配合 LB |
| 几何定义 | FL-centreline 换中心线 ×0.9；geometry-avg 改 `fl_mode`/`pa_at` | 单变量时可信；多变量时不可归因 |
| 后处理/池化 | FL-runmean 加 FL run 均值；PA-shrink 加 PA 收缩 | 方差平滑类改动最容易被本地低估 |

**干净的单变量实验只有两条：**

- **baseline → FL-centreline**：只改 FL 定义。
- **FL-centreline → FL-runmean**：只加 FL run 平滑。

其余候选要么同时改多项（geometry-avg、public-R34 PA），要么换模型
（FL-MAE FASC），要么是早期实现修复（first-square、aspect-fix）。

这也是为什么报告反复强调：**不要打包改“模型 + 几何 + 参数”**。
geometry-avg / FL-MAE FASC 两次“本地更好、LB 更差”就是打包改动的代价。

---

## 5. 怎么读台账

[`results/leaderboard.csv`](../results/leaderboard.csv) 的列：

| 列 | 含义 |
|---|---|
| `candidate` | 描述性名称，例如 `baseline`、`FL centreline x0.9` |
| `submission` | 对应的 CSV 文件名 |
| `recipe` | 这一版的构成和改动 |
| `public_lb` | 已验证的公开榜分数 |
| `evidence` | 分数来源：verified ledger / user-reported |
| `notes` | 结论、注意事项 |

三条阅读原则：

1. **按描述名读，不按编号读**。主线就是 baseline → FL-centreline →
   FL-runmean → PA-shrink。
2. **只有 `public_lb` 是排序证据**。`consensus_error`、`anchor_score`、
   本地 Dice/MAE 都只是诊断量，不能替代 LB。
3. **0.28653 不是单模型**。它是三路测量级融合
   （`fusion_v5_public5fold_v4.csv`，V5 + 公开五折 + V4）。
   单模型最好是 `fl_centreline_runmean.csv` 的 0.31673。

---

## 6. 常见误解

**“baseline 是第三个模型吗？”**
不是。baseline 是一个提交候选，它同时用了 B4 APO 和 B3 Tversky FASC 两个模型。

**“FL-centreline 比 baseline 多了几个模型？”**
没有多。两者用完全相同的两个模型，只改了 FL 的几何定义。

**“FL-runmean 为什么比 baseline 低这么多？”**
因为 FL-runmean = baseline + FL 中心线 ×0.9 + FL run 均值。两项都是
几何/后处理，没有换模型，合计 −0.01465（−4.4%）。

**“PA-shrink 比 FL-runmean 差吗？”**
不差。0.31672 vs 0.31673，差 0.00001，是噪声；两者实质并列。

**“public-R34 PA 不是本地更好吗？”**
本地共识误差确实更低（0.270 vs 0.278），但 LB 更差
（0.32867 vs 0.32665）。这是“本地共识不能排序 PA 改动”的直接反例。

---

<a id="legacy-mapping"></a>

## 7. 历史映射（旧编号 → 旧文件名 → 新文件名）

旧编号只保留在这里，用于对照历史报告和旧台账；公开文档不再使用它们。

| 旧编号 | 旧文件名 | 新文件名 | 描述名 |
|---|---|---|---|
| 001 | `submission_ours_fullw_single_001.csv` | `first_square_fasc.csv` | first version (square FASC) |
| 002 | `submission_ours_aspect_002.csv` | `aspect_fix_trial.csv` | aspect fix trial |
| 003 | `submission_ours_best_003.csv` | `baseline_b4_b3tversky.csv` | baseline |
| 004 | `submission_ours_oldapo_004.csv` | `old_apo_control.csv` | old APO control |
| 005 | `submission_ours_avg_005.csv` | `geometry_avg_pa08_rejected.csv` | geometry avg (rejected) |
| 006 | `submission_ours_flmae_006.csv` | `fasc_flmae_rejected.csv` | FL-MAE FASC (rejected) |
| 007 | `submission_ours_flref_007.csv` | `fl_centreline_x0.9.csv` | FL centreline ×0.9 |
| 008 | `submission_ours_two_model_008.csv` | `public_r34_pa_rejected.csv` | public R34 PA (rejected) |
| 009 | `submission_ours_two_model_009.csv` | `public_r34_pa_not_submitted.csv` | public R34 PA (not submitted) |
| 010 | `submission_ours_pashrink_010.csv` | `pa_shrink_not_submitted.csv` | PA shrink (not submitted) |
| 011 | `submission_ours_flrefpool_011.csv` | `fl_centreline_runmean.csv` | FL centreline + run-mean |
| 012 | `submission_ours_pashrink_pool_012.csv` | `fl_runmean_pa_shrink.csv` | FL run-mean + PA shrink |

融合和基线文件：

| 旧文件名 | 新文件名 |
|---|---|
| `submission_3way_ens_001.csv` | `fusion_v5_public5fold_v4.csv` |
| `submission_4way_ens_001.csv` | `fusion_4way.csv` |
| `submission_repro_own_001.csv` | `fusion_own_single_5fold.csv` |
| `submission_3way_v4v5ref_001.csv` | `fusion_v5_public_single_v4.csv` |
| `submission_ref_single_001.csv` | `public_r34_single_fold.csv` |
| `submission_repro_own_ens_001.csv` | `own_r34_5fold.csv` |
| `submission_repro_own_single_001.csv` | `own_r34_single_fold.csv` |
| `submission_repro_public_ens_001.csv` | `public_r34_5fold.csv` |
| `submission_own_ens_001.csv` | `own_r34_5fold_early.csv` |
| `submission_ultrasam_u1e22_robust_v1.csv` | `ultrasam_u1e22_robust.csv` |

未在公开台账中的历史文件（`submission_2way_*`、`submission_avg_*`、
`submission_3way_*` 的未核实变体、`ref_*` 等）保留原名，仅作历史留存。

---

## 8. 相关文件

| 文件 | 内容 |
|---|---|
| [`results/leaderboard.csv`](../results/leaderboard.csv) | 18 个提交的完整台账（描述名 + 文件名） |
| [`results/submissions/`](../results/submissions) | 保留的提交 CSV |
| [`results/geometry_ablation.csv`](../results/geometry_ablation.csv) | baseline / FL-centreline / FL-runmean / PA-shrink / public-R34 的几何对比 |
| [`experiments/two_model_geometry/REPORT.md`](../experiments/two_model_geometry/REPORT.md) | 指标、标签、几何的完整复盘（历史报告保留旧编号，可对照第 7 节） |
| [`analysis/fasc_optimization/apo_dice_search.md`](../analysis/fasc_optimization/apo_dice_search.md) | 早期基线、geometry-avg、FL-MAE FASC 的提交实测与归因 |
| [`results/legacy_ledger.md`](../results/legacy_ledger.md) | 原始提交台账（旧文件名，历史留存） |
