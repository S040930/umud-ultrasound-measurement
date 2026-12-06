# E3 参考训练配方复现结果：未超过基线

日期：2026-11-10  
服务器：新服务器 `yun.1617k.com:60521`（36 核 / 62 GB / RTX 3080 10 GB），项目 `/root/UMUD`，数据集完整解压（Fasc 2761 对）。  
环境：Python 3.12.7 venv，torch 2.8.0+cu128，torchvision 0.23.0，segmentation-models-pytorch 0.5.0，opencv-python-headless，scipy。  
性质：在我们固定的 `similarity090` 划分（1673 训练 / 418 验证）上，按参考 notebook 的 `train_seg.py` 配方重训标准 ResNet-34 U-Net；评估仍用我们的 512×512 `BOX > 0` 标签、阈值 0.5。

## 0. 结论

1. **参考 notebook 的强增强配方在 30 轮内严重欠拟合。** E3-reference（随机裁剪 60–100%、±10° 旋转、gamma、speckle）最佳 Dice 只有 0.133，训练集 Dice 0.180；模型连训练集都没拟合。
2. **弱增强能学，但仍低于基线。** E3-weak（只保留 resize、hflip、亮度）最佳 Dice 0.327、容差 F1 0.636，低于基线 0.351 / 0.673；组件检出 70.7% vs 73.8%，PA 代理中位 1.12° vs 0.92°。
3. **正样本加权只改变工作点，不提升 Dice。** E3-pw5（弱增强 + pos_weight=5）召回升到 0.609、训练集 Dice 0.417，但精度降到 0.217；严格 Dice 0.315、容差 F1 0.638，仍低于基线。
4. **参考公开单折权重的 0.368 没有被这套脚本复现。** 它在我们验证集上有 80.6% 的图像落在其训练折内；它用了 2761 张（含 670 个重复对）而不是 1673 张；实际训练配置未知。**在可复现的同划分训练里，基线仍是当前最好的 Fasc 模型。**
5. **参考 notebook 最值得借鉴的不再是训练配方**，而是：公开权重本身（若规则允许，可作第二条路径）、测量级集成、纹理角度分支（带置信度门控）、以及已在我们 V5 中的尺度/几何代码。不要为了复现 0.368 继续加长训练或加大增强，除非先解决数据重叠/数据量问题。

## 1. 实验设置

| 变体 | 输入 | 增强 | pos_weight | 优化 | 轮数 |
|---|---|---|---:|---|---:|
| 基线（已有） | 512×512 | hflip + 亮度 0.8–1.2 | 1 | Adam 1e-4，ReduceLROnPlateau | 18（早停） |
| 参考公开权重 | 384×576 | 无（推理） | — | — | — |
| E3-reference | 384×576 | 参考强增强 | 1 | AdamW 3e-4 + OneCycle | 30 |
| E3-weak | 384×576 | resize + hflip + 亮度 | 1 | AdamW 3e-4 + OneCycle | 30 |
| E3-pw5 | 384×576 | 同 E3-weak | 5 | AdamW 3e-4 + OneCycle | 30 |

所有 E3 变体：标准 `smp.Unet('resnet34')`，ImageNet ResNet-34 权重（离线加载，conv1 按 SMP 规则对 RGB 求和），BCE + soft Dice，batch 8，OneCycle `pct_start=0.1`，30 epochs，seed 42。

## 2. 结果

| 方案 | Dice | Precision | Recall | 容差 F1@1 | 训练集 Dice | 最佳轮次 |
|---|---:|---:|---:|---:|---:|---:|
| 基线（512，弱增强） | **0.3514** | **0.2861** | 0.4813 | **0.6732** | **0.4087** | 8 |
| 参考公开单折（384，其权重） | **0.3680** | 0.2613 | **0.6400** | **0.7169** | — | — |
| E3-reference（强增强） | 0.1332 | 0.0981 | 0.2441 | 0.2759 | 0.1805 | 7 |
| E3-weak（弱增强） | 0.3266 | 0.2440 | 0.5125 | 0.6363 | 0.3988 | 12 |
| E3-pw5（弱增强 + pos_weight 5） | 0.3148 | 0.2172 | 0.6095 | 0.6380 | 0.4170 | 15 |

组件级（E3-weak vs 基线；E3-reference/pw5 未做组件分析）：

| 指标 | 基线 | E3-weak |
|---|---:|---:|
| 组件检出率 | 0.7377 | 0.7072 |
| 长度加权覆盖 | 0.7743 | 0.7448 |
| 方向 MAE | 1.524° | 1.562° |
| 预测纯度 | 0.663 | 0.645 |
| PA 代理中位差 | 0.921° | 1.117° |
| PA 代理 p90 | 5.09° | 5.27° |

E3-weak 在严格指标、容差指标和组件几何上都略低于基线；它的召回更高（0.513 vs 0.481）但精度更低（0.244 vs 0.286），整体工作点没有优势。

## 3. 为什么会这样

### 3.1 强增强在 30 轮内学不动

E3-reference 的训练 loss 从 1.56 只降到 0.72，训练集 Dice 0.18；同配方弱增强 5 轮就到 0.308。说明随机裁剪/旋转/gamma/speckle 的组合对 1673 张、30 轮的训练太强，模型还没拟合细线就被正则化住了。参考公开权重可能用了更多数据（2761 张，含 670 个重复对）、更长训练或不同增强强度，脚本默认值不能直接复现。

### 3.2 弱增强接近基线，但 384×576 没有带来优势

E3-weak 的训练集 Dice 0.399，接近基线 0.409；验证 0.327 低于基线 0.351。说明模型能拟合训练集，但 384×576 + OneCycle 的泛化没有超过 512×512 基线。可能原因：384×576 的垂直分辨率更低（384 vs 512），细线在垂直方向更易丢失；或 OneCycle 30 轮的最佳点（第 12 轮）早于基线（第 8 轮）但没有更好。

### 3.3 pos_weight 只移动工作点

pos_weight=5 把召回从 0.513 提到 0.609、训练集 Dice 0.417，但精度从 0.244 降到 0.217；严格 Dice 和容差 F1 都没有改善。参考权重的“高召回、低精度、宽预测”工作点可以部分用正样本加权解释，但它的 Dice/几何优势仍无法复现。

### 3.4 参考权重的 0.368 很可能包含数据重叠

`reference_split_overlap.json` 显示：我们 418 张验证图中有 337 张（80.6%）落在参考模型的训练折里；只有 81 张真正留出。虽然“训练折内”和“留出”的 Dice 接近（0.367 vs 0.371），但 81 张仍可能包含同受试者/同视频的近邻帧，dHash 分组不是患者级身份。参考权重还用了 2761 张（我们排除的 670 个重复对也在它的训练池里）。因此 0.368 应视为**有重叠风险的上限**，不是同划分可复现的泛化成绩。

## 4. 对“借鉴参考 notebook”的修正

此前 [reference_model_eval.md](reference_model_eval.md) 把“训练配方”列为最高价值借鉴项。E3 实跑后需要修正：

- **训练配方不是可复现的提升项**：强增强 0.133，弱增强 0.327，均低于基线 0.351；pos_weight 也不提升 Dice。
- **公开权重本身**：如果比赛规则允许使用公开权重，它可以作为第二条 Fasc 路径；它与基线误差模式不同（高召回/宽预测），适合做测量级集成。但不要用它在我们验证集上的 0.368 作为无偏泛化成绩。
- **测量级集成**：仍值得做，且成本低；先平均 PA/FL/MT 测量值，不平均概率图。
- **纹理角度分支**：仍值得做，但必须加置信度门控；参考权重已经把检出率提到 78.7%，纹理的边际收益需要重新评估。
- **尺度/几何代码**：V5 已有同源代码，不改 V5。

## 5. 建议的下一步

按性价比：

1. **如果公开权重可用**：把参考公开单折 Fasc 权重作为第二条路径，与我们的基线在 PA/FL/MT 测量层平均；在一个真正独立的分组折/测试集上评估，不用当前 418 张验证集下结论。
2. **如果必须自训**：先加入 670 个重复对（只进训练，不进验证）或把训练集扩到 2761 张，再试 30 轮弱增强；这是目前唯一能解释参考权重差距的变量。成本约 15–20 分钟。
3. **停止 FASC 模型侧调参**：基线 0.351 / 检出 73.8% / 方向 1.52° 仍是可复现的最好结果；把预算转到 APO（MT 直接依赖）和下游 PA/FL/MT 几何。
4. 不建议继续加长强增强训练（E3-reference 从 0.133 起步，30 轮内没有改善趋势）或继续调 pos_weight（只改变工作点）。

## 6. 复现

新服务器：

```bash
cd /root/UMUD
# E3-reference（强增强，已跑完，阴性）
/root/umud-venv/bin/python experiments/fasc_optimization/run_e3.py \
  --root /root/UMUD \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --output runs/e3_recipe_001 --encoder-weights /root/UMUD/resnet34_imagenet.pth \
  --aug reference --epochs 30 --batch-size 8 --workers 8

# E3-weak（弱增强，已跑完）
/root/umud-venv/bin/python experiments/fasc_optimization/run_e3.py \
  --root /root/UMUD \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --output runs/e3_recipe_weak_001 --encoder-weights /root/UMUD/resnet34_imagenet.pth \
  --aug weak --epochs 30 --batch-size 8 --workers 8

# E3-pw5（弱增强 + pos_weight 5，已跑完）
/root/umud-venv/bin/python experiments/fasc_optimization/run_e3.py \
  --root /root/UMUD \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --output runs/e3_recipe_pw5_001 --encoder-weights /root/UMUD/resnet34_imagenet.pth \
  --aug weak --pos-weight 5 --epochs 30 --batch-size 8 --workers 8
```

本地结果文件：`analysis/fasc_optimization/remote/e3_runs/`（三个 run 的 summary/history/config）、`remote/e3weak_summary.json`、`remote/e3weak_validation_per_image.csv`；E3-weak 组件分析：`component_geometry_e3weak.csv`、`pa_proxy_e3weak.csv`、`error_decomposition_e3weak.csv`。
