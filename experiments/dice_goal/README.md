# dice_goal — Apo/Fasc validation Dice experiments

目标：Apo Dice > 0.85、Fasc Dice > 0.45，EfficientNet-B3 起步，单模型、无融合、
无 TTA；验证集使用预审计的 `proposed_similarity_split_090_v2`（无跨集合重复/
近重复）。

数据、预处理数组与权重路径见 [`../../docs/reproduction.md`](../../docs/reproduction.md)。

| 文件 | 作用 |
|---|---|
| `build_refprep.py` | 生成 `artifacts/prep/refprep05{,_384}` 中间数组（图像、`>0.5` 标签、group） |
| `build_clean_prep.py` | 从 `refprep05` 与 manifest 构建 clean-split 数组；`--label box` 生成连续标签，`--grid 512/960/1152` 生成对应网格 |
| `train_native.py` | 原生尺度训练（原生 1:1 裁剪、强增强、SWA、canonical 选轮） |
| `train_ref_enc.py` | 参考 384×576 训练器（Tversky / clDice / 距离辅助头），提交 003–012 的 Tversky FASC 腿 |
| `eval_final.py` | 三种协议评估：canonical 512×512、512×768 网格、原生掩膜 |
| `verify_goal.py` | 重跑泄漏审计并断言 Apo>0.85、Fasc>0.45 |
| `panels.py` | GT/预测/TP-FP-FN 三联图 |
| `apo_infer_scan.py` | Apo 推理变体与阈值扫描 |
| `hrnet/`, `mask2former/` | FASC 架构对照基线 |
| `RESULTS.md` | 实验记录与归因 |
| `final_report.md` | 最终报告（协议、结果、限制） |
| `results/` | 逐图 CSV、汇总 JSON、结果摘要 |

关键结论：Fasc 的 1 像素线在 `INTER_AREA > 0.5` 下会被打碎（77 段/图，
真实约 15 段）；改用 canonical 的 `>0` 连续标签并在原生尺度训练后，canonical
Dice 从 0.388 提到 0.4585。Apo 的 GT 是两条横贯全图的腱膜带，全高裁剪
（512×704）比 448×672 好；B3 到 0.8432，B4+SWA 继续往上。
