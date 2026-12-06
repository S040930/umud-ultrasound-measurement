# 固定划分预处理对照

比较同一单通道 ImageNet 初始化 ResNet-34 U-Net 的三种输入网格：512×512、384×576 与 512×768（高×宽），分别针对 APO 和 Fasc。512×768 是基于标签网格敏感性而增加的候选，不是已经验证更优的方案。训练图像用 PIL 双线性、灰度 /255；标签依据原始大小用 BOX >0 或最近邻 >127，直接缩放到各训练网格；随机水平翻转和亮度扰动一致。优化器 Adam 1e-4、BCE+soft Dice、batch 4、上限 50 轮、ReduceLROnPlateau 及早停、seed 42。各路对照使用同一代码、固定标签和参数；此实验不声称复现 V4/V6 的历史训练实现或检查点。

每轮验证使用对应输入大小，输出先 sigmoid，再双线性缩放到共同 512×512 网格，和 V4 当前 512 标签计算逐图 Dice（平滑 1）、Precision、Recall，阈值严格大于 0.5、FP32、无 TTA。以该相同 Dice 保存最佳轮。此比较同时改变输入大小、长宽比例、标签网格及其重采样，不能解释为单一长宽比或单一分辨率的因果作用。固定标签让比较可追溯，但也可能偏向 square 路径，尤其是肌束细线；下一步须再比较保持比例加 padding，并结合 PA/FL/MT 真值。

已实际发现：将 384×576 二值标签视为概率图并按此方案映射回共同网格，和直接生成的 512×512 标签比较，APO Dice 均值 0.9655，Fasc 0.7266；不是模型结果，也不是模型理论上限。见 [网格往返明细](../../analysis/data_alignment_audit/grid_roundtrip_per_image.csv)。

## 输入与执行

Linux x86_64、Python 3.11、CUDA GPU；精确依赖版本见 `requirements-prod.txt`，开发/测试依赖分别见 `requirements-dev.txt` 和 `requirements-test.txt`。安装对应 CUDA 的 PyTorch 及固定依赖，并确保 ImageNet 权重已缓存或运行时可合法下载。`ROOT` 必须包含 `umud-dataset/apo_imgs_v1` 等目录；固定 manifest 为仓库 `notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv`。脚本核对 manifest SHA-256 及该任务全部保留训练/验证图像和掩膜的原始 SHA-256，不允许覆盖输出目录。

在仓库根目录的 CUDA 环境中运行（按需求改为实际路径）：

```sh
ROOT=/path/to/workspace
MANIFEST="$ROOT/notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv"
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task apo --size square512 --output /path/to/results/apo_square
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task apo --size wide384x576 --output /path/to/results/apo_wide
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task apo --size wide512x768 --output /path/to/results/apo_wide512
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task fasc --size square512 --output /path/to/results/fasc_square
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task fasc --size wide384x576 --output /path/to/results/fasc_wide
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$MANIFEST" --task fasc --size wide512x768 --output /path/to/results/fasc_wide512
python experiments/preprocessing/compare.py /path/to/results/apo_square /path/to/results/apo_wide --manifest "$MANIFEST" --output /path/to/results/apo_comparison
python experiments/preprocessing/compare.py /path/to/results/fasc_square /path/to/results/fasc_wide --manifest "$MANIFEST" --output /path/to/results/fasc_comparison
python experiments/preprocessing/compare.py /path/to/results/apo_square /path/to/results/apo_wide512 --manifest "$MANIFEST" --output /path/to/results/apo_comparison_wide512
python experiments/preprocessing/compare.py /path/to/results/fasc_square /path/to/results/fasc_wide512 --manifest "$MANIFEST" --output /path/to/results/fasc_comparison_wide512
```

不同参数或重复训练应放在新的目录。对照使用相同的代码版本、固定依赖、硬件、参数和随机种子。训练结束输出记录环境、checkpoint、epoch 耗时、CPU RSS、GPU 峰值、逐图和逐组指标、float16 验证概率（由 FP32 计算，量化后保存）与完成标记。对照工具接受任意两种不同的已支持网格作为基线与候选，核对参数、权重摘要、固定 manifest、逐图 ID 和 group ID，生成逐图配对差值和按近似组抽样的 95% bootstrap 描述区间。近似组不是已证实的受试者；区间不覆盖训练随机性和验证集选模偏差。概率图经 float16 量化，不承诺精确复现 FP32 阈值边界；所存逐图指标来自未量化 FP32。

## 资源与已验证范围

每次训练单 GPU、4 个 PyTorch CPU 线程、训练及验证各 4 个持久化数据加载进程，逐图读取且不缓存全数据；建议至少 12 GiB GPU、16 GiB 系统内存、12 GiB 可用磁盘。按历史相近规模实验估算单任务数小时，六路预计数小时至一天以上，具体取决于设备及早停；尚无本实验 GPU 实测。每 epoch 记录耗时和内存用于超过 5 分钟的训练性能诊断，瓶颈需基于实测分析。每路验证概率约为 `N×512×512×2` 字节（Fasc 约 209 MiB，APO 约 105 MiB），另需 checkpoint、训练数据和工作空间。

本机无 CUDA/MPS，未运行生产模型或训练。`python experiments/preprocessing/check.py` 已对两个任务、三种尺寸各用真实验证样本和微型卷积模型检查输入尺寸、标签、共同网格、指标及反向传播；对照工具另用明确标识的合成结果验证 ID、分组和已知差值。另按 V5 原始表达式逐张复核了全部 627 张验证标签的 512 网格，结果完全一致。这些 CPU 检查不能代替实际 GPU 正反向及完整训练。`grid_fidelity.py` 逐张处理全部 627 张验证标签，当前环境实测 2.29 秒、峰值 RSS 213.3 MiB，无 GPU，不执行模型推理。

更大输入的 GPU 显存需求尚未实测。若 512×768 在 batch 4 下超出显存，应对所有候选统一调整 batch 后重新运行对照；不能只对该分支改 batch 并把差异解释为输入网格的单独效果。更多标签往返结果见 [网格敏感性报告](../../analysis/data_alignment_audit/grid_options_report.md)。

## 使用相似度增强的候选划分

[候选划分及局限](../../analysis/data_alignment_audit/split_similarity_report.md) 是探索性方案，不能直接使用旧划分训练的检查点来评估新验证集。必须在候选划分上从头训练各个模型，比较时始终使用同一 manifest。示例：

```sh
CANDIDATE="$ROOT/analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$CANDIDATE" --split similarity090 --task fasc --size square512 --output /path/to/results/fasc_candidate_square
python experiments/preprocessing/run.py --root "$ROOT" --manifest "$CANDIDATE" --split similarity090 --task fasc --size wide512x768 --output /path/to/results/fasc_candidate_wide
python experiments/preprocessing/compare.py /path/to/results/fasc_candidate_square /path/to/results/fasc_candidate_wide --manifest "$CANDIDATE" --output /path/to/results/fasc_candidate_comparison
```

候选划分显式指定 `--split similarity090`；省略时只接受旧清单。代码验证对应 SHA-256，并以合并后的相似度连通分量作为逐组指标及 bootstrap 单位。分量是图像相似性近似，不代表真实受试者。候选 v2 的 APO 训练/验证为 838/210，Fasc 为 1673/418；3139 行均为 kept=1；该清单只支持此处项目代码，不替换 V6 内嵌的旧清单。

2026-11-10 远程 4090 只读数据加载基准（与训练并行，400 张 Fasc）：0 个 worker 39.49 张/秒、4 个 worker 130.67 张/秒；结果受并行训练和磁盘缓存影响，不代表端到端训练提速。现统一使用 4 个 worker。先前单 worker 配置的中途检查点不与该配置混用。

## 对比度和损失函数对照

脚本支持 `--contrast raw|autocontrast`，后者在缩放后做 PIL 每图 1% 截断的自动对比度，标签保持不变；支持 `--loss bce_dice|focal_dice`，后者以 gamma=2 的 focal BCE 代替 BCE，Dice 项保持不变。默认是 `raw` 和 `bce_dice`。比较时在同一代码版本、划分、网格及训练配置下只改变一个参数，运行 `compare.py`。与旧版本相比 config 中 `loss` 由描述性文字改为选项名称，历史结果应保留原来的对照结果，勿跨代码版本强行比较。

远程 RTX 4090 实测方形 Fasc 约 15 秒/epoch，训练主进程峰值 RSS 约 1.6 GiB、GPU 张量峰值约 1.2 GiB，另有数据加载进程及框架显存开销；通常每路约 5–15 分钟，受早停、I/O 和环境影响。训练保留 float16 验证概率约 209 MiB、checkpoint 等文件；推荐预留 2 GiB/路。具体结果和划分局限见 [Fasc 诊断](../../analysis/data_alignment_audit/fasc_diagnosis.md)。原始对比度实验结束后通过独立脚本目录和 `run_loss_remote.sh` 排队执行损失对照，防止改动进行中的脚本或并发争用 GPU。
