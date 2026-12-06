# B3 各预训练权重对本任务的适配性

日期：2026-11-12  
方法：结构兼容性实测 + 真实超声图上的 BatchNorm 域差距实测。**没有训练任何模型。**  
脚本：`/root/UMUD/experiments/notebook_borrow/b3_probe.py`，日志 `/root/UMUD/logs/b3_probe.log`。

## 0. 结论

**换哪个 ImageNet 预训练权重，领域差距几乎不动。** 六个可下载的检查点，域差距指标落在 0.310–0.355 这个窄带里，极差 0.045，只相当于水平值本身的 13%。差距的主体是「ImageNet 自然图像 vs 超声」这件事本身，不是「哪套数据增广训出来的 ImageNet」。

所以它是**排在最后的一位**，前面还有三项各有实测或结构上的理由：训练预算（已实测 +15 epoch 得 0.114 mm）、损失函数针对断线、分辨率。详见 `b3_param_design.md` §5。

## 1. 结构兼容性（实测）

三种实现在参数量和卷积层形状上**逐层完全一致**：

| 实现 | 参数量（不含 fc） | 卷积层数 | 卷积形状序列 |
|---|---:|---:|---|
| smp 自带编码器（`_efficientnet.py`） | 10.70M | 130 | 基准 |
| timm `efficientnet_b3` | 10.70M | 130 | 完全相同 |
| timm `tf_efficientnet_b3` | 10.70M | 130 | 完全相同 |

差别只在**命名**（smp 用 `_conv_stem`/`_bn0`/`_blocks`，timm 用 `conv_stem`/`bn1`）。所以 timm 那几档权重可以按顺序映射进现有编码器槽位，不需要改架构。

代价：smp 的 `encoder_weights` 只认 `imagenet` / `advprop` / `None` 三个值；要用 timm 的权重，得 `encoder_weights=None` 再手工灌 state_dict，约十几行代码。**架构上全部可用，只是接驳成本不同。**

## 2. 各权重的来源

| 调用方式 | 实际权重 | 预训练数据 | 训练分辨率 |
|---|---|---|---|
| `smp`, `encoder_weights="imagenet"` | Google 原始 B3 检查点（AutoAugment 训练） | ImageNet-1k | 300×300 |
| `smp`, `encoder_weights="advprop"` | AdvProp 版 | ImageNet-1k + 对抗样本 | 300×300 |
| timm `tf_efficientnet_b3.in1k` | TF 移植的原版 | ImageNet-1k | 300×300 |
| timm `tf_efficientnet_b3.aa_in1k` | AutoAugment | ImageNet-1k | 300×300 |
| timm `tf_efficientnet_b3.ap_in1k` | AdvProp | ImageNet-1k + 对抗样本 | 300×300 |
| timm `tf_efficientnet_b3.ns_jft_in1k` | NoisyStudent | JFT-300M 伪标签 → ImageNet 微调 | 300×300 |
| timm `efficientnet_b3.ra2_in1k` | RandAugment2 + EMA | ImageNet-1k | 288×288 |

`ra2_in1k` 这一档**没测**：hf-mirror 上没有对应文件，下载会挂住，其余六档正常。

### 2.1 权重来源已逐位核对

把 130 个卷积权重按顺序逐个相减：

| 对比 | 逐位相同的卷积 | 最大差值 |
|---|---:|---:|
| smp `imagenet` vs timm `aa_in1k` | **130 / 130** | **0.0000** |
| smp `advprop` vs timm `ap_in1k` | **130 / 130** | **0.0000** |
| smp `imagenet` vs timm `tf_efficientnet_b3.in1k` | 0 / 130 | 3.863 |

所以 **smp 那两份就是 AutoAugment 版和 AdvProp 版**，不是近似，是完全相同。"朴素 ImageNet"（`tf_efficientnet_b3.in1k`）是另一份完全不同的权重，来自 timm 自己的发布，不是谷歌的。

**结论：之前跑的 B3 用的不是"朴素 ImageNet"，就是谷歌官方的 AutoAugment 检查点。**

### 2.2 谷歌官方发布的 B3 有哪些

| 官方发布 | 下载 | 对应的 PyTorch 权重 | 状态 |
|---|---|---|---|
| EfficientNet-B3（论文版，AutoAugment） | `efficientnet/ckpts/efficientnet-b3.tar.gz`，106 MB，可访问 | = smp `imagenet` = timm `aa_in1k` | **已逐位核对，就是它** |
| EfficientNet-B3-AP（AdvProp） | 同目录 `efficientnet-b3-ap.tar.gz` 现在返回 228 字节的错误页，已被移除 | = smp `advprop` = timm `ap_in1k` | 权重以 PyTorch 形式存留，已逐位核对 |
| EfficientNet-B3 NoisyStudent | `efficientnet/noisystudent/noisy_student_efficientnet-b3.tar.gz`，90 MB，可访问 | timm `ns_jft_in1k` | **未逐位核对**（需把 TF 检查点转换后才能比） |

谷歌的存储桶（`storage.googleapis.com`）从服务器**可以直接访问**，不像 GitHub 和 huggingface.co 那样会卡。但那三份都是 TF 格式的 checkpoint，要转成 PyTorch 才能用；而对应的 PyTorch 版本已经在手上，且前两份已经验证逐位相同。**直接用官方 tar.gz 没有任何额外收益。**

因此"谷歌官方 B3"不是一个新选项——它就是上面六份里的三份。

## 3. 域差距实测

做法：取 48 张真实 FASC 训练图（`refprep05`，缩放到 384×576、除以 255，与训练时完全一致），前向冻结的预训练编码器，对全部 77 层 BatchNorm 比较**我们数据产生的批统计量**和**权重里存的预训练统计量**：

```
z_c = |μ_c − running_mean_c| / sqrt(running_var_c)
```

| 权重 | meanZ | medZ | z>2 通道占比 | 方差比中位数 | 浅层Z | 深层Z | 深层存活通道 |
|---|---:|---:|---:|---:|---:|---:|---:|
| smp `imagenet` (≈aa) | 0.355 | 0.296 | 0.1% | 0.36 | 0.30 | 0.34 | 100% |
| smp `advprop` (≈ap) | **0.310** | **0.255** | 0.1% | 0.50 | 0.29 | 0.31 | 100% |
| tf `in1k` | 0.336 | 0.278 | 0.1% | 0.37 | 0.28 | 0.32 | 100% |
| tf `ap_in1k` | 0.313 | 0.255 | 0.1% | 0.50 | 0.29 | 0.32 | 100% |
| tf `aa_in1k` | 0.355 | 0.295 | 0.1% | 0.35 | 0.30 | 0.34 | 100% |
| tf `ns_jft_in1k` | 0.345 | 0.286 | 0.1% | 0.36 | **0.24** | 0.34 | 100% |

怎么读：

- **z 在 0.3 左右**：我们的激活均值偏离预训练统计量约 0.3 个标准差。不是灾难性的错位（那会是 z > 2），但也不是"刚好对上"。
- **z>2 的通道只占 0.1%**：没有任何一层被彻底打乱，六份权重都能直接用。
- **方差比 0.35–0.50**：我们的激活方差只有预训练预期的三分之一到一半——超声图像比 ImageNet 的照片分布**单调得多**。这一项六份权重差别不大。
- **浅层 Z 和深层 Z 几乎一样**（0.24–0.30 vs 0.31–0.34）：差距不是集中在某一层，而是均匀分布在整个编码器。这意味着它不是"某一层对不上"，而是整体的域差异。
- **AdvProp 系（advprop / ap_in1k）z 最低**，`ns_jft` 的浅层最低（0.24）。但这点差别（0.31 vs 0.36）放到 0.3 的水平上只有 15%，而且没有经过下游任务验证，不足以下结论说它更好。

## 4. 结构性约束：1 像素线在每个编码器层级都是亚像素

这一条与选哪份权重无关，但它决定了预训练权重能起多大作用。

标注是 **1 像素宽**的折线。原图 512×768，训练时缩到 384×576，线宽变成 0.75 像素。再经过编码器各层：

| 层级 | 分辨率 | 步长 | 线宽（像素） |
|---|---|---:|---:|
| 输入 | 384×576 | 1 | 0.75 |
| stage 1 | 192×288 | 2 | 0.375 |
| stage 2 | 96×144 | 4 | 0.19 |
| stage 3 | 48×72 | 8 | 0.09 |
| stage 4 | 24×36 | 16 | 0.05 |
| stage 5 | 12×18 | 32 | 0.02 |

**目标在任何一层编码器特征图上都不足一个像素。** 编码器不可能"表示"这条线，它只能提供边缘/纹理线索，真正的重建靠解码器和 skip connection。

所以：

- 预训练权重的影响主要在 stage 1–2（高频边缘响应），而 ImageNet 各变体在这一层的差别本来就小（浅层 Z 全在 0.24–0.30）。
- 指望换个预训练权重解决断线/粘连，方向就不对——那是损失函数和解码器的事。

## 5. 逐项适配性判断

| 权重 | 适配性 | 理由 |
|---|---|---|
| smp `imagenet` | 中 | 已被实测（FL 3.492）。域差距 0.355，六份里最高一档 |
| smp `advprop` | 中偏高 | 域差距最低（0.310），接驳零成本（改一个字符串）。**如果只试一个，试这个最便宜** |
| tf `ns_jft_in1k` | 中偏高 | 预训练数据最大（JFT-300M），浅层 Z 最低（0.24）。但要手写权重映射 |
| tf `ap_in1k` | 等同 advprop | 与 smp `advprop` 逐位相同，没有单独试的意义 |
| tf `aa_in1k` | 等同 smp `imagenet` | 与 smp `imagenet` 逐位相同 |
| tf `in1k` | 低 | 不是谷歌的权重，是 timm 自己的发布；与 smp `imagenet` 130 个卷积无一相同 |
| `ra2_in1k` | 未知 | 下载不到，未测 |

## 6. 建议

1. **不要现在换。** 六份权重的域差距极差只有 0.045，而我们的种子噪声是 0.07 mm FL、+15 epoch 能拿到 0.114 mm。这个量级下面的差别测不出来。
2. 如果一定要试，只试 **`smp/advprop`**——它改一个字符串就能跑，域差距最低，是成本最低的对照。判据仍按 `b3_param_design.md` §5：FL MAE 改善 ≥ 0.10 mm 才算数，且要第二个种子复现。
3. **真正的适配性问题不在这些权重之间，而在"ImageNet vs 医学影像"这一层。** 如果以后要认真解决初始化，方向是换域内预训练（超声/医学影像基础模型），而不是在 ImageNet 的几种增广配方之间挑。

## 7. 这个评估的局限

- **z 分数只量"统计量偏了多少"，不量"特征好不好用"。** 一个域差距大但特征通用的权重，可能比域差距小的更好。这是排序先验，不是结论。
- **没做下游验证。** 唯一的判据仍然是 f0 跑一遍看 FL MAE，20 分钟一次。
- **输入没有做 ImageNet 归一化**（管线只有 `x/255`，`seg.py:50`），而预训练期望的是减均值除标准差。这会让前几层的 z 偏大，但对六份权重是同样的偏差，不影响它们之间的相对比较。
- 只有 48 张图、单批次统计，没有做多种子或分来源采样。
