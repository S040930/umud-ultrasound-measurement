# HRNet 精确率导向 Tversky 对照

为减少 HRNet 的误检和偏宽，在原 HRNet-W18 基线基础上只将 soft Dice 损失替换为 Tversky（假阳性权重 α=0.7，假阴性 β=0.3），保留 BCE、网络、数据、增强、seed 0、batch 8、40 轮、AdamW 和 OneCycle。以 512×768 grid Dice 选轮，512×512 输入做 canonical 验证；不使用融合、TTA 和阈值调优。前后向、有限梯度及完整验证冒烟通过。

第 22 轮 grid Dice 0.408492 最佳，canonical Dice 0.426409；原 HRNet 第 29 轮 0.441520，U-Net 0.458546。相比原 HRNet 平均差 −0.015111，418 图中 143 提升、275 下降，179 组件 bootstrap 10000 次、seed 0 的 95% 区间 [−0.03033, −0.00419]；相比 U-Net 平均差 −0.032138，区间 [−0.04294, −0.02080]。该区间不包含训练种子与模型选择不确定性，验证集已反复用于模型选择。

几何诊断以 batch 1 重算：Tversky/原 HRNet 精确率 0.4616/0.4108、召回 0.4140/0.5033、真值距预测 ≤2 像素 0.5948/0.6761、预测距真值 ≤2 像素 0.8325/0.7727、预测宽度代理 2.3738/2.6397 像素。精确率和宽度代理改善，但覆盖和召回下降，Dice 整体变差。宽度为面积/骨架长度的图级代理，非物理宽度，断裂和重采样会影响数值。与训练入口评估可能有 bfloat16/推理批次导致的数值差异，原因未确认。

训练耗时 2205 秒，GPU 分配峰值 3.25 GiB、主进程 RSS 约 1.83 GiB；逐批读取数据，CPU、环境和磁盘预算见上级 README。完整曲线和资源日志位于 [precision](precision/)，汇总见 [paired_summary.json](precision/paired_summary.json)，几何逐图结果位于 `precision/runs/hrnet_precision_diag/per_image.csv`。服务器结果为 `~/umud_mask2former/runs/hrnet_precision_e40/`。本次不支持替换原 HRNet 或 U-Net，下一步应先核对漏检和标注，再设计受控对照。
