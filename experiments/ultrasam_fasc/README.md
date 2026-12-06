# UltraSam FASC 双路实验

状态：2026-11-14 已在 Linux x86-64 / Python 3.10 / RTX 4080 SUPER 32GB CUDA 服务器完成双路检查、40轮训练和 epoch40 配对验证。结果与限制见 [REPORT.md](REPORT.md)。仅改变 FASC；沿用 B4 APO 和 007 几何。双路比较完整方案，不能归因于预训练单因素。

## U1 任务适配 notebook（已完成训练，未选出候选权重）

入口：[`../../notebooks/UltraSam/UltraSam_FASC_U1.ipynb`](../../notebooks/UltraSam/UltraSam_FASC_U1.ipynb)。这是调用完整仓库共享实现的服务器 notebook，不是自包含权重或环境安装包。Python 3.10、Linux x86-64、CUDA bf16；依赖继续使用本目录精确版本文件。本次服务器训练与结果见 [U1_REPORT.md](U1_REPORT.md)。

U1 保留 512×768 输入、BCE+Dice 和既有数据规则；每层特征投影128通道，融合256通道，残差双卷积解码器逐级16→8→4→2→1，通道128/64/32/16；灰度浅层2/4/8分支32/64/128通道。前3轮冻结encoder，此后block5–8峰值LR5e-6，block9–12为1e-5，decoder及浅层2e-4；patch、绝对位置参数及前4个block保持冻结。batch2、累积4、40轮、seed42；其余优化器/预热规则沿用原协议。B0/U0 历史结构、权重恢复和主分析不变。

第8轮起每2轮运行418图的几何/结构评价，保存逐图结果但不重复保存概率。训练时需 `--baseline` 指向已有B0 epoch40评价目录，及 `--apo-checkpoint` / `--apo-maps` 指向原共享B4资产。仅在PA/FL均不劣、至少一项改善且结构/失败率不退步时参与开发选模，取组合代理最低者为 `best_proxy.pt`；没有合格候选则明确不选择。GT几何失败不再使U1结构筛选天然失败；采用共同GT有效集和配对角有效集，额外约束角缺失、无段及预测失败数。此规则仅适用于U1开发筛选，不重写历史U0结论；包含开发选模与条件有效集偏差，不是独立验证或部署决定。最终状态见 `selection.json`，所有实际配置记录于 `protocol.json`。

本次运行按 notebook 流程先执行测试和100步校准，再开启训练；9项回归测试通过，校准验证损失0.9024、重复推理误差0。40轮训练和17次418图开发评价全部完成，耗时6051.5秒；CUDA allocated/reserved峰值4.65/4.88GB，进程树PSS峰值约2.14GiB，输出约7.51GB。所有开发候选均未满足选模门槛，`selection.json` 明确为 `no_eligible_checkpoint`，不生成 `best_proxy.pt`；导出保持关闭。详细比较及限制见 [U1_REPORT.md](U1_REPORT.md)。Notebook 默认开关仍全为False；不下载、安装、自动提交或在OOM后自动降配。数据逐图读取，不将全数据或特征载入内存。

CPU回归入口：`python experiments/ultrasam_fasc/test_u1.py`。形状测试使用编码器替身，仅核验解码器张量路径；真实ViTSAM权重、GPU梯度和显存由服务器check核验。现有 `test_protocol.py` 可继续通过pytest执行。

## 固定协议（已完成的 B0/U0）

similarity090_v2 的1673训练/418验证，所有源文件逐个校验SHA-256；近似组件不等于患者。输入始终512×768（高×宽），标签原始灰度大图PIL BOX>0、小图NEAREST>127，不串联二值重采样。翻转0.5、gamma/gain均为[0.9,1.1]，无旋转/裁剪/噪声。两路 BCE+Dice，smooth=1，无类别加权。

B0为本地ImageNet初始化B3 U-Net，batch8。U0为官方ViTSAM Base，四个同stride16中间层加卷积细化与浅层skip，batch2累积4次；全部像素监督，无提示/查询。原始位置参数1024，运行时插值至32×48 token。

seed42、40轮、前三轮冻结编码器并预热decoder；第4轮B0全编码器解冻，U0仅最后4层解冻并在一轮内预热。AdamW betas=(.9,.999), eps=1e-8；encoder LR B0=1e-4/U0=1e-5，decoder=3e-4；余弦衰减至10%；wd=1e-4，bias/归一化无衰减；bf16、FP32 loss、clip1。固定epoch40主结论，保存10/20/30/40、best_loss诊断及last含优化器。无自动重试、降分辨率、调参、TTA、融合或续训接口。

## 离线资产和依赖

生产/开发/测试直接依赖分别精确固定在requirements文件。服务器使用独立 `/data/UMUD_ultrasam/venv`，Python 3.10.14、PyTorch 2.4.1+cu121；`pip check` 通过，完整实际环境保存在 `/data/UMUD_ultrasam/environment-freeze.txt` 和各 run 的 `environment.txt`。pip-tools 完整闭包锁定因镜像读取超时未生成；复现实验时应使用保存的 freeze 并留意平台差异，不能把直接依赖表称作完整锁文件。

B0 `--weights` 接受本地SMP EfficientNet-B3 encoder state_dict（可含_fc分类层，加载前丢弃；RGB stem按通道求和）。不接受现役FASC模型作初始化。U0接受官方OpenMMLab UltraSam.pth的state_dict/backbone命名；严格加载全部保留编码器参数，不识别的结构立即停止。官方来源：https://github.com/CAMMA-public/UltraSam 。加载报告保留预期丢弃头的全部键。两个权重文件均由执行方事先准备；所有入口不联网下载。

训练前须核对公开预训练来源/样本标识与本地数据；拿不到完整清单时保持“预训练重叠尚未排除”。

## 标准运行流程

从项目根目录运行，所有输出目录必须全新：

```sh
python experiments/ultrasam_fasc/run.py check --arm U0 --weights /assets/UltraSam.pth --out /runs/u0_check
python experiments/ultrasam_fasc/run.py check --arm B0 --weights /assets/b3_encoder.pth --out /runs/b0_check
python -m pytest experiments/ultrasam_fasc/test_protocol.py
python experiments/ultrasam_fasc/run.py train --arm B0 --weights /assets/b3_encoder.pth --out /runs/b0
python experiments/ultrasam_fasc/run.py train --arm U0 --weights /assets/UltraSam.pth --out /runs/u0
```

`check`核验数据、加载、前后向、冻结层及有限梯度，然后在临时模型上执行100次优化器更新、完整验证及重复推理，记录资源与数值波动；不保存校准后权重。完整训练前须先审查此资源校准结果。

验证需先为全部418张FASC验证图生成同一份B4 APO概率。可将验证图按清单链接到一个目录，再调用export；其输出含B4源文件哈希。不要使用历史不明的APO概率目录。

```sh
python experiments/ultrasam_fasc/run.py export --checkpoint /runs/b0/epoch_40.pt --apo-checkpoint server_export/checkpoints/apo_b4_fullw_e40_apo_best.pt --images /data/fasc_validation_links --out /runs/apo_validation
python experiments/ultrasam_fasc/run.py evaluate --checkpoint /runs/b0/epoch_40.pt --apo-checkpoint server_export/checkpoints/apo_b4_fullw_e40_apo_best.pt --apo-maps /runs/apo_validation --out /runs/b0_eval
python experiments/ultrasam_fasc/run.py evaluate --checkpoint /runs/u0/epoch_40.pt --apo-checkpoint server_export/checkpoints/apo_b4_fullw_e40_apo_best.pt --apo-maps /runs/apo_validation --out /runs/u0_eval
python experiments/ultrasam_fasc/run.py compare --baseline /runs/b0_eval --candidate /runs/u0_eval --out /runs/comparison
```

export也用于测试图，输出每张`原文件名.npz`的apo/fasc(float16)/shape，与既有缓存接口兼容；APO固定FP32单次推理，FASC bf16。输出不做视频平滑；既有007下游的PA处理保持不变。不自动提交比赛。

## 评价与停止规则

grid严格Dice/Precision/Recall、1/2px双向覆盖；canonical只resize长方形概率，不重跑方形输入。复用val_segment_gap段匹配与几何库，canonical512、固定.09单位/px，只报告代理；FL中心线×.9、PA@.9，两路同APO。失败行保留fallback和ok标记，不丢弃；MT不作为FASC误差输出。

compare要求两路全部418行、epoch40、相同ID/组件/APO哈希；PA/FL均不劣且改善至少.1°或.2mm，段角误差下降、检出不降、额外段及无段图不增；组件bootstrap10000次seed42，ΔQ=(ΔPA/6+ΔFL/12)/3的95%上界<0才判值得复验。角误差缺失或GT几何失败时保守不通过，报告有效样本数；不把条件角度均值当完整覆盖指标。其他情况保留部署，无自动参数搜索。bootstrap不涵盖种子与选模偏差。

## 资源与验证状态

4 CPU线程、4 loader，逐图读取，不缓存全量图像/特征；建议32GB RAM、30GB磁盘。服务器实测 B0 40轮 27.2分钟，U0 40轮 46.6分钟；训练期峰值 CUDA allocated/reserved 分别为 B0 7.38/7.77 GB、U0 2.68/2.96 GB，进程树 PSS 峰值分别约 2.33/2.08 GiB。两路均完成100步校准、完整验证和重复推理，重复推理最大绝对误差为0。每轮记录时间、CUDA allocated/reserved峰值、主进程RSS和进程树PSS；OOM写failure.json并停止，不静默修改batch。每张验证概率约0.75MiB，418张约314MiB/路。2026-11-14 已按固定协议完成训练与配对评价；预训练重叠仍未排除，单种子和代理测量限制见报告。

## 概率到测量的链路审计（2026-11-15）

结果见 [`../../analysis/fasc_optimization/u1_chain_20261115/REPORT.md`](../../analysis/fasc_optimization/u1_chain_20261115/REPORT.md)。已在原服务器用既有B0/U1 e14/e22/e40权重重建418图概率并复现原指标，定位4mm硬过滤、深度拟合切换及隐藏FL正弦兜底。诊断规则未写入生产几何；没有训练或提交。

`infer_chain.py` 顺序推理既有检查点并调用 `audit_chain.py`；后者也可直接接受 `--probabilities NAME=DIRECTORY` 读取概率。`audit_oracles.py` 对每次角度/位置干预重新求交点，并提供不使用GT的兜底诊断。`summarize_chain.py DIRECTORY` 从逐图追踪生成独立公式重建与10000次组件bootstrap。CPU回归：`python experiments/ultrasam_fasc/test_chain.py`。参数、平台、运行命令和资源实测均在链路报告；流式概率磁盘预留4GiB以上、主机内存4GiB以上，CUDA bf16推理峰值allocated约1.47GiB，全阶段CPU审计约121秒。

## robust_v1 完整修复

实现、运行参数和接口见 [ROBUST_V1.md](ROBUST_V1.md)。新增独立measure_robust，原measure逐字节保留；一次提段后区分长段交点与短段方向支持，同时启用PA外推保护和FL稳健兜底。robust_pipeline.py提供缓存评价与单帧CSV导出，Notebook新增独立入口且默认关闭；不依赖旧best_proxy.pt，不重训或自动部署。验证参考固定为原007，全部418图与179组件；八组对照、状态统计、bootstrap和候选判定均落盘。

完成结果：[robust_v1报告](../../analysis/fasc_optimization/robust_v1_20261115/REPORT.md)。完整修复选中U1 e22作为探索性候选；小幅Q改善的区间跨零，未部署或提交。
