# robust_v1：单模型完整测量修复

Python 3.10 / Linux x86-64；复用本目录生产、开发和测试依赖及服务器环境记录，不新增依赖。当前入口为 `robust_pipeline.py`；Notebook新增robust_v1独立单元，所有执行开关默认False。原训练流程、历史 `measure()`、B4 APO和部署默认行为不变。

## 固定规则

新 `measure_robust(p_apo,p_fasc,mx,my)` 固定采用007的MT定义、PA@0.9、中心线FL×0.9。概率阈值严格>0.5；面积≥6像素、细长比≥3、原ROI和局部PA(2°,60°)保持。一次连通域计算后分长段≥4mm、短段[1.5,4)mm。

长段PA深度拟合必须≥5段、跨度≥0.2、0.9超出观测范围≤0.15、长度加权RMS≤3°、结果有限且在(2°,60°)，否则用长段局部PA长度加权中位数。短段仅在无长段时救援方向：以每段PA为中心收集±7.5°；总长度最大优先，其次段数更多、中心角更小；需≥3段、总支持长度≥6mm、占全部短段长度≥60%、加权MAD≤3°。不将短段直接延长求交。

正常FL交点与长度加权中位数不变；无合格交点时正弦分母只用方向中位数。MT须正且有限，乘0.9前FL须在(10,300)mm，否则明确降级到70mm，不截断成边界值。没有可靠方向才将PA降级为15°。全部阈值是固定工程假设，本轮不扫参数。

返回原测量字段以及quality。segs只保留长段、原4列；无效交点内部为NaN，报告显式转换为null，并记录invalid_intersections。quality包括pa_source、fl_source、reason、long_count、short_count、pa_fit和short_support；数值支持不足的原因可追踪。ok仅代表有方向支持，不代表交点成功；必须分别统计FL来源。输入网格不匹配、概率非有限或超出[0,1]、像素尺度非正时直接报错。

## 八组缓存评价

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python experiments/ultrasam_fasc/robust_pipeline.py evaluate \
  --root /home/linux/UMUD_ultrasam \
  --maps-root /data/UMUD_ultrasam/runs/chain_diagnostic_20261115/reconstructed \
  --apo-maps /data/UMUD_ultrasam/runs/apo_validation \
  --apo-checkpoint /home/linux/umud_mask2former/apo_baseline.pt \
  --out /data/UMUD_ultrasam/runs/NEW_ROBUST_EVALUATION
```

复用4个既有检查点的FP32概率，读取inference.json确认权重来源。仅缺失图像在新输出目录重建，需要CUDA bf16及元数据指定的原权重；不修改旧缓存。不缺图时CPU即可。逐张核对原始mask SHA、APO来源和概率SHA；标签参考始终是原007，不使用新规则重新生成真值。每张验证长段表和MT与旧流程一致。所有418图、8组结果写入per_image.jsonl，包含状态、参考、误差和共享结构指标；不删除失败图。

summary.json输出均值、p95、分支数量与严重程度。regression_cases.json追踪image_2412和image_2583。选择修复后Q最低的U1 e14/e22/e40，与原B0及修复B0分别比较；179组件bootstrap10000次seed42。两项均改善且两个95%CI上界<0为worth_replication；均改善但证据不足为exploratory_gain；否则no_development_gain。不是独立泛化或榜单结论。

## 单帧导出

先使用Notebook的RUN_ROBUST_CACHE或原run.py export，从selection.json指定的现有checkpoint生成测试apo/fasc/shape缓存。之后：

```sh
python experiments/ultrasam_fasc/robust_pipeline.py export \
  --cache-dir /runs/SELECTED_SINGLE_MODEL_TEST_CACHE \
  --scale-table experiments/two_model_geometry/cache/scale_test.csv \
  --selection /runs/ROBUST_EVALUATION/selection.json \
  --out /runs/NEW_ROBUST_CSV
```

只接受exploratory_gain或worth_replication状态，核对FASC和APO来源哈希，要求全部309图。独立逐帧测量，不调用跨帧PA/FL汇总，不融合。submission.csv保持image_id/pa_deg/fl_mm/mt_mm、既有范围及三位小数；preclip.jsonl记录限制前值、触发字段和quality。验证使用未限制数值。不自动提交或部署。

## 测试与资源

`python experiments/ultrasam_fasc/test_robust.py`，以及既有test_chain.py、test_u1.py。测试包含正常交点回归、PA边界、短段冲突/救援、无APO/方向、非法正弦长度、JSON严格序列化、309图CSV端到端和三种候选状态。Notebook代码单元需语法检查，执行开关保持False。

缓存评价4 CPU线程、逐图读取，无全量图像/特征驻留。预留4GiB内存、4GiB磁盘，预计数分钟；如缺失缓存，重建成本参考前次4检查点83秒GPU推理和约2.45GiB完整FP32概率。结果记录实际耗时、峰值RSS与最终PSS，超过5分钟需定位耗时。所有新运行目录必须不存在，异常写failure.json，停止而不自动改参数。

## 本次结果

完整八组验证已完成：U1 e22获exploratory_gain，Q=0.27100，相比原B0=0.27221仅小幅改善，两个区间都跨零。PA变差、FL改善；image_2583爆值消除，image_2412因短段角MAD过大拒绝救援。本轮不修改固定规则。详见[完整报告](../../analysis/fasc_optimization/robust_v1_20261115/REPORT.md)。服务器用时260秒，峰值RSS约169MiB、最终PSS约145MiB；全部概率均复用。20项修复单测在本机/服务器通过，另9项相关回归本机通过。未生成真实测试CSV或提交。
