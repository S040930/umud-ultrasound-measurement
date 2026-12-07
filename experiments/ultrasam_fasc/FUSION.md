# U1 单模型与历史五折融合

> Historical note: this report uses the original internal candidate IDs
> (003, 007, 011, …). The public repository now names candidates
> descriptively; the mapping is in
> [`../../docs/candidate_guide.md`](../../docs/candidate_guide.md#legacy-mapping).


2026-11-15：用户报告 `submission_ultrasam_u1e22_robust_v1.csv` 的 LB 为 **0.37925**，未转化为榜单收益。用户解除不融合限制，允许复用历史多折与单折融合方式。

本轮固定候选：U1 e22 robust_v1 单模型与自训 ResNet-34 五折，各占 0.5；独立平均最终 PA、FL、MT 测量值，不平均概率图。复用现成 CSV，不训练、不重新推理。五折输入为 `submissions/submission_repro_own_ens_001.csv`，历史 LB 0.36105。新候选成绩未知，不能由两路成绩推算融合成绩。

```bash
python experiments/notebook_borrow/fuse_submissions.py \
  --a submissions/submission_ultrasam_u1e22_robust_v1.csv \
  --b submissions/submission_repro_own_ens_001.csv \
  --w-b 0.5 \
  --out submissions/submission_u1e22_robust_own5fold_5050.csv
```

输出及输入 SHA-256、配方见 `submissions/submission_u1e22_robust_own5fold_5050.manifest.json`。已逐一核对 309 张真实测试图 ID、唯一性、字段、有限数值、合法范围以及融合算术（3 位小数误差不超过 0.0005）。单 CPU，实测低于 1 秒，仅读取四个小 CSV，内存低于 1 GiB；不使用 GPU。

历史最佳现成文件 `submissions/submission_3way_ens_001.csv`（V5 0.4 + 公开五折 0.4 + V4 0.2）记录 LB **0.28653**。已核验其 SHA-256 与历史记录一致，309 张测试 ID 和字段均通过；部分历史模型权重缺失，现成 CSV 可用。截止前若只剩一次提交，优先使用这个已有成绩证据的文件。以上均未自动上传或提交。
