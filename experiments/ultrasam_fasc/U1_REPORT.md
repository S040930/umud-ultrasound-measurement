# UltraSam FASC U1 服务器实验报告

日期：2026-11-15  
服务器项目：`/home/linux/UMUD_ultrasam`  
结果目录：`/data/UMUD_ultrasam/runs/u1_task_v1`  
Notebook：`/home/linux/UMUD_ultrasam/notebooks/UltraSam/UltraSam_FASC_U1.ipynb`

## 结论

U1 完成 40 轮训练和全部 17 次开发评价，但没有检查点通过预设选模门槛。`selection.json` 和 `complete.json` 均为 `no_eligible_checkpoint`，因此没有生成 `best_proxy.pt`，也没有执行缓存导出。

Dice 最高的开发检查点是 epoch 14（0.3217，对照 B0 的 0.2739），但它的 PA 代理误差为 2.4478°、FL 代理误差为 5.5149mm，均高于 B0（2.3063°、5.1869mm），不符合入选条件。epoch 40 的 Dice 为 0.2565，PA/FL 代理误差为 2.4117°/6.6711mm。Dice 改善不能替代几何与结构门槛。

| 开发结果 | Dice | PA 代理误差 | FL 代理误差 | 段检出率 | 无预测段比例 |
|---|---:|---:|---:|---:|---:|
| B0 epoch 40 基线 | 0.2739 | 2.3063° | 5.1869mm | 0.3750 | 4.78% |
| U1 epoch 14（Dice 最高，未入选） | 0.3217 | 2.4478° | 5.5149mm | 0.3850 | 5.02% |
| U1 epoch 40 | 0.2565 | 2.4117° | 6.6711mm | 0.3801 | 4.78% |

开发集代理指标不是官方成绩或独立物理真值。该验证集同时参与周期评价和检查点筛选，结果包含选模偏差。

## 执行和验证

- 设备与环境：RTX 4080 SUPER 32GB，Linux x86-64，Python 3.10.12，PyTorch 2.4.1+cu121，CUDA bf16。
- 数据：固定划分 1,673 张训练图、418 张验证图；B0 epoch 40 逐图结果及同源 B4 APO 缓存均与 U1 配对。
- 回归测试：9 项通过（2.55秒）。
- U1 100 步校准：40.41秒；验证损失 0.90237；CUDA 峰值 4.64GB；重复推理最大绝对误差 0；加载 171 个编码器 state_dict 项。
- 训练：40轮、8,400个 optimizer step；最佳验证损失 0.72163（epoch 14），epoch 40 验证损失 0.78966。训练轮次累计 3,945.2秒，周期开发评价累计 2,074.9秒，notebook 阶段总耗时 6,051.5秒（约100.9分钟）。
- 资源：训练期 CUDA allocated/reserved 峰值 4.646/4.876GB；进程树 PSS 峰值约 2.14GiB；运行目录约 7.51GB。未发生 OOM。
- 候选评价：epoch 8、10、…、40，共17次；eligible 数量为0。最佳未合格 partial proxy 出现在 epoch 22（0.28355），但它不满足完整筛选条件。

## 权重与产物

U1 从安全提取的 UltraSam encoder state_dict 初始化，SHA-256：`f7fec90f5ae15845e3aa77df90483ed37d0901ce26e3cd666182fdc9c6c9c376`。训练遵循 notebook 的新目录 `u1_task_v1`，没有续训 U0 权重。当前保留 `epoch_*.pt`、`best_loss.pt`、`last.pt`、逐轮历史、协议、加载报告和逐候选逐图结果；`best_proxy.pt` 不存在是筛选结果，不是运行失败。导出开关关闭，未产生测试集缓存。

复现入口与完整指标：服务器目录 `/data/UMUD_ultrasam/runs/u1_task_v1`；测试和校准记录在 `/data/UMUD_ultrasam/runs/u1_task_v1_check`。

## 限制

单随机种子；同一开发集用于逐轮评价和选模；PA/FL 为代理误差；UltraSam 预训练数据重叠尚未排除。因此本次结果不构成独立泛化结论或部署/提交依据。

## 后续链路诊断（2026-11-15）

原权重和原结果未变。后续服务器重现发现4mm提段门槛及未单独标记的FL正弦兜底会吞掉部分分割收益；仅在兜底使用当前模型段角中位数的事后诊断，使e22 FL代理MAE由5.6281降到4.8387mm，但组件区间仍跨零，不是榜单提升证据，也未部署。完整证据及限制见 [链路审计报告](../../analysis/fasc_optimization/u1_chain_20261115/REPORT.md)。
