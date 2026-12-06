# E1 实跑结果：中心线目标与 clDice 均未超过基线

日期：2026-11-10  
服务器：`/root/autodl-tmp/UMUD/runs/fasc_e1_001`（高斯目标）、`runs/fasc_e1b_001`（二值目标 + clDice）。  
固定条件：`similarity090` 划分、ResNet-34 U-Net、512×512、seed 42、Adam 1e-4、训练 1673 / 验证 418。

## 结果对比

| 方案 | 最佳轮次 | Dice | Precision | Recall | 容差 F1@1 | Precision@1 | Recall@1 | 训练集 Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线 BCE+soft Dice | 8 | **0.3514** | **0.2861** | 0.4813 | **0.6732** | **0.6832** | 0.6635 | **0.4087** |
| E1 高斯热图 + clDice 0.3 | 16 | 0.2652 | 0.1680 | 0.6673 | 0.5873 | 0.5090 | 0.7204 | 未测（第 26 轮手动停止） |
| E1b 二值 + clDice 0.2 | 7 | 0.3405 | 0.2713 | **0.4874** | 0.6505 | 0.6600 | **0.6664** | 0.3969 |

E1 的最佳轮次来自 `history.csv`；该次运行在第 26 轮被手动停止，未生成最终 probabilities/summary。E1b 完整跑完（第 17 轮早停）。

## 组件级对比（E1b vs 基线）

| 指标 | 基线 | E1b | 判断 |
|---|---:|---:|---|
| 组件检出率 | 0.7377 | 0.7447 | +0.007，基本持平 |
| 长度加权覆盖 | 0.7743 | 0.7762 | 基本持平 |
| 方向 MAE | 1.524° | 1.508° | 基本持平 |
| 预测纯度 | 0.663 | 0.632 | 变差 |
| PA 代理中位差 | 0.921° | 0.948° | 略差 |
| 预测宽度 | 1.975 px | 2.032 px | 更宽 |
| 预测/标注面积比 | 1.630 | 1.695 | 更宽 |

## 结论

1. **高斯热图目标不适合当前设置。** 它把 BCE/Dice 的监督从 1 像素中心线扩展到 2–4 像素的软目标，模型学会的是更宽的概率脊：召回升到 0.67，但精度掉到 0.168，严格 Dice 掉到 0.265，容差 F1 也低于基线。不能通过“更平滑的目标”解决细线问题，至少 σ=1.5、全量替换目标的做法不行。
2. **clDice 0.2 在二值目标上基本中性偏负。** 检出率 +0.007、方向误差 −0.016°，但纯度、PA 代理和严格 Dice 都略差；预测反而更宽（2.03 px）。它没有解决“概率脊沿线断续”的主要缺口，也没有带来可用的几何收益。
3. **基线仍然是目前最好的 Fasc 配置。** 不建议把 E1/E1b 的权重接入下游。

## 下一步候选

按预期收益排序：

1. **E2：768×768（保持长宽比 letterbox），基线 BCE+Dice，不加高斯/clDice。** 直接测试分辨率；原生 1 像素线在 768 下的有效采样比 512 高约 50%。成本约 30–40 分钟。
2. **E1c：二值目标 + Tversky（α=0.7，β=0.3）或正样本加权 BCE。** 只改召回工作点，不加宽目标；需要看容差 F1 和 PA 代理是否同时改善。成本约 20 分钟。
3. **E3：基线 + 更强增强（±8–10° 旋转、gamma、speckle）+ 来源均衡采样，训练更久。** 针对第 8 轮后过拟合和来源分布错位。成本约 30–40 分钟。
4. 若以上都不超过基线，**停止 Fasc 模型侧优化**，把预算转向 APO（MT 直接依赖）和下游 PA/FL/MT 几何流程；当前组件方向误差 1.5°、PA 代理中位 0.92°，Fasc 已不是最明显的瓶颈。

## 复现

```bash
# E1 高斯目标（已停止）
/root/miniconda3/bin/python experiments/fasc_optimization/run_e1.py \
  --root /root/autodl-tmp/UMUD \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --output runs/fasc_e1_001 --target gaussian --sigma 1.5 --cldice-weight 0.3 --epochs 50

# E1b 二值目标 + clDice（已跑完）
/root/miniconda3/bin/python experiments/fasc_optimization/run_e1.py \
  --root /root/autodl-tmp/UMUD \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --output runs/fasc_e1b_001 --target binary --cldice-weight 0.2 --epochs 40
```

分析脚本：`analysis/fasc_optimization/error_decomposition.py`、`component_geometry.py`、`pa_proxy.py`；E1b 结果文件带 `_e1b` 后缀。
