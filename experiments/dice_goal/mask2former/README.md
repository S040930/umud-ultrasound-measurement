# Mask2Former 对照实验

Apo 与 Fasc 独立训练；每项单模型、40 轮、seed 0，无 TTA 和融合。固定 Hugging Face 模型 `facebook/mask2former-swin-tiny-ade-semantic` 的 revision `c8cf1b5e823aee214d937d0d001c1850ba44ef6a`，`pytorch_model.bin` SHA-256 `97bb47771b1f679d0d8b2de75f2d48ce8ad53a60ab56d489c792d48ccb044500`。初始化时只重置不匹配的类别头；两类为背景和前景，另有模型内部的 no-object 类。模型语义类别分数来自查询类别 softmax 和掩膜 sigmoid 的加权求和；两类取 argmax，未在验证集调阈值。

使用原始图像逐张读取、与 `build_clean_prep.py` 一致的 BOX 标签、既有训练增强和固定 manifest；每次运行开始校验 manifest、每个样本的图像与掩膜 SHA-256，以及训练和验证的 ID、组、连通分量和灰度哈希隔离。Fasc 推理时直接读取原图并缩放为 512×512；Apo 缩放为 512×768，语义分数缩放至 512×512。与 U-Net 的 canonical 基线比较，但模型、预训练权重、损失和语义决策规则均不同，不能单独归因于某一改变。

## 环境和资源

Linux x86-64、Python 3.10、CUDA 驱动与 PyTorch CUDA 12.1 兼容；生产、开发和测试依赖分别为 `requirements-prod.txt`、`requirements-dev.txt` 和 `requirements-test.txt`（主要直接依赖固定版本）。运行时需联网获取约 190 MB 权重，按固定 SHA-256 验证。建议单 GPU、4 个数据加载进程、至少 16 GiB 主机内存和 10 GiB 剩余磁盘（环境、缓存与两个模型的 best/last checkpoint）；显存及耗时必须先实测。数据逐样本读取；不将数据集整体载入内存。每个 epoch 的耗时、GPU 峰值和主训练进程 RSS 高水位写入 `history.jsonl`；主进程 RSS 不包含数据加载子进程。运行时间取决于服务器，先用 smoke 结果估计；超过 5 分钟或 1 GB 时需结合这些测量分析瓶颈。

## 运行

以服务器上 `~/umud-dataset`、`~/umud_mask2former` 的布局为例（数据清单中的路径相对于 `--root`）：

```bash
cd ~/umud_mask2former
python -m pip install -r experiments/dice_goal/mask2former/requirements-prod.txt
python experiments/dice_goal/mask2former/test_protocol.py
python experiments/dice_goal/mask2former/train.py --root "$HOME" \
  --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
  --baseline-dir experiments/dice_goal/results --task apo --batch 2 \
  --out runs/apo_smoke --smoke
```

对 `fasc` 重复 smoke，确保完整验证和显存均正常。根据实测选 `--batch 1`、`2` 或 `4`；通过梯度累积保持有效 batch 4。去掉 `--smoke` 并使用新的 `--out`，分别运行 apo 和 fasc 的完整 40 轮。输出目录必须不存在，避免覆盖。每项包含 `config.json`、`history.jsonl`、`best.pt`、`last.pt`、`per_image.csv`、`evaluation.json`、`result.json` 和低分样本面板。面板从左到右为原图、真值、预测、TP/漏检/误检差异。记录完整安装版本：`python -m pip freeze > runs/environment-freeze.txt`。

基线 CSV 必须与验证集 image ID 严格一致。该验证集历史上已反复参与选模；单种子结果和对 0.85/0.45 的判断仅供探索。最佳 epoch 的训练继续暴露于同一验证集，需以独立留出集或多个种子进一步验证。

## 本次服务器实测（2026-11-13）

服务器报告 RTX 4080 SUPER、32,760 MiB 显存、31 GiB 主机内存；Conda Python 3.10.14 与 PyTorch 2.4.1 CUDA 12.1，通过 `venv --system-site-packages` 隔离新增依赖，完整版本记录在服务器 `~/umud_mask2former/environment-freeze.txt`。权重 SHA-256 与上文一致，训练和验证源文件哈希核验通过。batch 4 的 Apo/Fasc 冒烟测试峰值分别为 8.39/6.94 GiB GPU 显存，均完成两个训练 batch 和完整验证。Apo 正式训练前两轮各约 85.5 秒，主进程 RSS 高水位约 2.01 GiB；一次运行中 GPU 利用率采样约 59–66%，单个加载子进程 RSS 约 1.4 GiB（RSS 包含共享页，不能简单相加得到实际内存）。速度和显存会随服务器负载变化。完整训练耗时与结果以输出记录为准。

训练第 9 轮的一次 `/proc/*/smaps_rollup` 采样：主进程 PSS 约 940 MiB，4 个加载子进程合计约 1.24 GiB，合计约 2.18 GiB；GPU 利用率采样约 59–66%。这是采样值而非全程峰值。图像解码/增强使用 4 个加载进程、样本流式读取，未见明显内存压力；完整训练预计远超 5 分钟，逐轮耗时与 GPU 峰值可用于后续性能分析。

**较新的 Apo 历史参考**：计划中的逐图配对文件是 512×704 训练的 B4 U-Net（0.8479）。之后导出的同一 clean split 记录另有 512×768 全宽 B4 U-Net 两个 seed 的 canonical Dice 0.85041 / 0.85046（见 `server_export/analysis/fasc_optimization/apo_dice_search.md` 及 `verify_goal.json`）。所以判断是否替换现有最好模型时还必须对照 0.85046；本实验提供的逐图配对差值仍对应 0.8479 基线，不能把它当作与全宽模型的配对差值。

`requirements-lock-linux.txt` 记录本次 Python 运行时依赖闭包的实际精确版本；GPU 基础来自 Conda 构建 `pytorch-2.4.1-py3.10_cuda12.1_cudnn9.1.0_0`、`torchvision-0.19.1-py310_cu121` 和 `pytorch-cuda-12.1-ha16c6d3_5`。服务器的完整 `pip freeze` 还包含继承的非实验包和 Conda 本地构建路径，不能作为跨机器可直接安装的锁文件。

完成训练后可通过独立 `evaluate.py` 入口复算：使用与训练相同的 `--root`、`--manifest`、`--baseline-dir`、`--model-dir`，并传入 `--checkpoint runs/apo_full_b4/best.pt --out runs/apo_reeval`。该入口重新核验数据、权重、模型配置和预处理配置，再生成逐图结果与面板。`compare.py --task apo --per-image runs/apo_full_b4/per_image.csv --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv` 可复算分组 bootstrap。

本次完整运行，Apo 耗时 3430 秒、GPU 峰值 8.39 GiB，Fasc 耗时 6315 秒、GPU 峰值 6.94 GiB；Fasc 逐轮约 155–161 秒，主进程 RSS 高水位约 2.03 GiB。PSS 与 GPU 利用率采样仅覆盖 Apo 的一次采样，不能视作 Fasc 的全程峰值或完整性能剖析。两项最佳 checkpoint 在空闲 GPU、相同 CPU 线程设置下独立复评，分别精确复现训练入口的 0.848347280808204 和 0.4225858958157518。训练日志、逐图结果和诊断见 `results/`，权重保存在服务器 `~/umud_mask2former/runs/{apo,fasc}_full_b4/`。

Fasc 探索性辅助监督：`train.py --task fasc --batch 4 --aux-weight 1.0` 从 pixel decoder 特征通过 1×1 卷积预测肌束像素，增加权重 1.0 的 BCE；该辅助头仅训练使用，checkpoint 同时记录辅助头权重，验证和推理仍只使用查询预测。`--aux-weight 0` 为原对照配方。服务器 batch 4 冒烟峰值 6.94 GiB、主进程峰值 RSS 约 2.07 GiB；完整 40 轮估计约 1 小时 45 分钟，结果以实测记录为准。该辅助项不是距离变换监督，不能用来证明距离监督的效果。

`eval_fasc_letterbox.py` 对固定 checkpoint 做保比例缩放、黑色补边、去边后映射到 canonical 网格；补边在本实验中对模型可见且未传入 pixel mask。原图和标签归一化坐标对应是尚未完全验证的假设。该脚本逐图推理、数据不整体加载，预计服务器运行约 1 分钟、需一张 GPU 和与推理相同的模型及数据磁盘空间；所用硬件、环境和依赖版本与上文相同。

`--foreground-sampling` 仅改变训练中匹配到类别 1 的掩膜损失采样；随机保留原不确定性采样的一半，另四分之一从前景像素中心采样，四分之一从以标签膨胀 2 像素的邻域像素中心采样，均有放回。背景与空前景沿用原规则，匹配器、查询输出和验证不使用目标引导采样。全程会改变随机数消耗，因此单次对照仍包含训练随机波动。先用 batch 4 smoke 测量显存；完整 40 轮预计至少约 1 小时 45 分钟，具体耗时和主进程内存以 `history.jsonl`、`result.json` 为准。其他硬件与环境要求同上。

Fasc 两种模型逐图配对几何诊断见 [`results/fasc_unet_m2f_joint_diagnosis.md`](results/fasc_unet_m2f_joint_diagnosis.md)，包含可复核样例和 U-Net 重跑与历史分数的差异。`compare_unet_geometry.py` 的额外隔离依赖版本见 `requirements-diagnostic.txt`，基础环境和实际资源见报告。

Fasc 前景采样 40 轮已完成，最佳第 29 轮独立复评 Dice 0.434246；相较原 Mask2Former 提高但未超过 U-Net，单种子和组件 bootstrap 的限制见 [前景采样报告](results/fasc_foreground_sampling_report.md)，包含逐图、几何及性能结果。
