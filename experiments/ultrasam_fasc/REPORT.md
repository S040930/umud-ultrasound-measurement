# UltraSam 肌束分割双路验证报告

**执行日期：** 2026-11-14  
**结论：** `retain_deployment`；本轮不替换当前部署方案。  
**服务器：** NVIDIA RTX 4080 SUPER 32 GB，Linux x86-64，Python 3.10.14，PyTorch 2.4.1+cu121。

## 实验协议与数据

按固定协议运行 B0（SMP EfficientNet-B3 U-Net）与 U0（UltraSam ViTSAM）两路，seed 42、输入 512×768、40 轮，epoch40 为主分析检查点。训练集 1,673 张，验证集 418 张；manifest SHA-256 为 `4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4`。服务器逐项验证了清单内图像和掩码哈希，两路使用相同验证 ID、组件和 APO 概率图。

检查、训练和评价均使用独立目录；协议测试为 **4 passed**。B0/U0 的 100 步校准分别用时 16.12/28.36 秒，重复推理最大绝对误差均为 0。U0 官方 checkpoint 使用 `weights_only=True` 和精确 safe-globals 读取后，仅导出纯 `state_dict`；没有使用 `weights_only=False`。

权重和产物来源：

| 资产 | 来源与 SHA-256 |
|---|---|
| B0 ImageNet encoder | [SMP 官方 Hub](https://huggingface.co/smp-hub/efficientnet-b3.imagenet)，revision `074c54a6c473e0d294690d49cedb6cf463e7127d`；源 safetensors `d95605b0390229a5aa0431a4f8231f175a31ce7a86b7a75200b8702207245253`；导出的 encoder state `ad18914b7f12b3f8e6495f23c3e90c50c4f3ff4b612d1eb9bf2872b4d9727ba8` |
| U0 UltraSam | [UltraSam 官方仓库](https://github.com/CAMMA-public/UltraSam) 所链接的官方 S3 checkpoint；原文件 `d7c223dd03f56b0b77cd246aa3edfae651e99f0ee2dde2e8c50eda7b21fa8a0c`；安全提取后的 state dict `f7fec90f5ae15845e3aa77df90483ed37d0901ce26e3cd666182fdc9c6c9c376` |
| 共享 B4 APO | `/home/linux/umud_mask2former/apo_baseline.pt`；`81b5026e4f1b45f860f781264e571064bfee63ac77e468c9171b88688d4352a7` |
| B0 epoch40 | `46f1d4364f086704f04d0b59f8530b916ca8ddaa0841fd03ec201698c4f90da6` |
| U0 epoch40 | `a206ec7b802a8fa0f916cc3e43ba8d45ec9d314a9f87fa9e611d4d7f1377bf01` |

预训练来源没有提供可完整核对的样本清单，因此**预训练与本地数据重叠尚未排除**。

## 训练与资源

| 路线 | 总训练时间 | 最佳验证损失（诊断） | epoch40 验证损失 | 峰值 CUDA allocated / reserved | 峰值进程树 PSS |
|---|---:|---:|---:|---:|---:|
| B0 | 27.2 分钟 | 0.7249（epoch11） | 0.7713 | 7.38 / 7.77 GB | 2.33 GiB |
| U0 | 46.6 分钟 | 0.7277（epoch13） | 0.7661 | 2.68 / 2.96 GB | 2.08 GiB |

两路均按 epoch40 评价；`best_loss` 仅作诊断。运行使用 4 个 CPU 线程、4 个 DataLoader worker，逐图读取，没有全量加载数据。专用环境的 `pip check` 通过；精确实际环境保存在服务器 `/data/UMUD_ultrasam/environment-freeze.txt` 和每个 run 的 `environment.txt`。pip-tools 未能完成传递依赖锁定（镜像下载超时），所以 freeze 是本次环境记录，不能当作跨平台锁文件。

## Epoch40 验证指标

像素指标及覆盖率均为 418 张均值；配对差为 U0−B0。1/2 px 覆盖率分别报告 GT 覆盖和预测覆盖。几何 MAE 保留协议定义的 fallback 值并以全 418 张为分母。

| 指标 | B0 | U0 | 配对差 U0−B0 |
|---|---:|---:|---:|
| Dice | 0.2739 | 0.2796 | +0.0058 |
| Precision | 0.2734 | 0.2669 | −0.0064 |
| Recall | 0.2894 | 0.3118 | +0.0225 |
| GT 覆盖率 ≤1 px | 0.5164 | 0.5184 | +0.0020 |
| GT 覆盖率 ≤2 px | 0.5881 | 0.5861 | −0.0020 |
| 预测覆盖率 ≤1 px | 0.6215 | 0.6022 | −0.0193 |
| 预测覆盖率 ≤2 px | 0.7415 | 0.7194 | −0.0221 |
| Canonical-grid Dice（诊断） | 0.2810 | 0.2880 | +0.0070 |
| PA 代理 MAE | 2.3063° | 2.5125° | +0.2062° |
| FL 代理 MAE | 5.1869 mm | 5.8875 mm | +0.7007 mm |
| 匹配段角误差 | 1.1984°（n=380） | 1.2175°（n=375） | +0.0320°（共同有效 n=363） |
| 段检出率 | 0.3750（n=401） | 0.3252（n=401） | −0.0499 |
| 多余段数 | 2.7717（n=403） | 2.4591（n=403） | −0.3127 |
| 无预测段图像 | 20/418（4.78%） | 27/418（6.46%） | +7 张 |

PA/FL 组合代理量按预定公式得到 ΔQ（U0−B0）= **+0.0309**，组件 bootstrap 10,000 次、seed42 的 95% CI 为 **[+0.0071, +0.0618]**。正值表示 U0 误差较大。三项门槛均未通过：U0 的 PA/FL 代理误差都更高；有效段角误差和检出率较差且无段图像更多；bootstrap 区间上界也未低于 0。U0 的 Dice 和 recall 略高、多余段数较少，但不足以抵消几何与检出门槛的退步。

因此保留现有部署方案；该结果不构成替换依据。几何指标是固定 007 流程下的代理量，不是官方分数或临床测量。解释还受单种子、重复使用开发集、17 张 GT 几何失败图，以及预训练重叠未排除的限制；该 bootstrap 不包括种子和选模偏差。

## 服务器产物

- 工作区：`/home/linux/UMUD_ultrasam`
- 运行结果：`/data/UMUD_ultrasam/runs/{b0,u0,apo_validation,b0_eval,u0_eval,comparison}`
- 检查结果：`/data/UMUD_ultrasam/runs/{b0_check,u0_check_safeweights}`
- 逐图结果：`b0_eval/per_image.json` 与 `u0_eval/per_image.json`
- 配对 bootstrap：`comparison/comparison.json`
- 完整环境：`/data/UMUD_ultrasam/environment-freeze.txt`
