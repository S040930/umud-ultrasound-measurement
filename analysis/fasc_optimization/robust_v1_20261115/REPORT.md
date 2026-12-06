# robust_v1 完整修复验证

固定标签侧007参考，全部418图；以下为未截断的开发代理，不是官方成绩。

| 模型 | 流程 | PA MAE | FL MAE | Q | 常数FL图数 |
|---|---|---:|---:|---:|---:|
| B0_e40 | legacy | 2.30632 | 5.18687 | 0.27221 | 20 |
| B0_e40 | robust_v1 | 2.34054 | 5.12226 | 0.27232 | 18 |
| U1_e14 | legacy | 2.44778 | 5.51490 | 0.28918 | 21 |
| U1_e14 | robust_v1 | 2.53274 | 5.29975 | 0.28792 | 21 |
| U1_e22 | legacy | 2.28986 | 5.62809 | 0.28355 | 20 |
| U1_e22 | robust_v1 | 2.45872 | 4.83867 | 0.27100 | 20 |
| U1_e40 | legacy | 2.41165 | 6.67110 | 0.31929 | 20 |
| U1_e40 | robust_v1 | 2.49216 | 5.20014 | 0.28290 | 20 |

## 候选

```json
{
  "status": "exploratory_gain",
  "arm": "U1_e22",
  "checkpoint": "/data/UMUD_ultrasam/runs/u1_task_v1/epoch_22.pt",
  "checkpoint_sha256": "56c10ec9047e8e9b79e44ef1db4a0bf6b77b2c08903f0972b0e299cfd0b31cfb",
  "apo_checkpoint_sha256": "81b5026e4f1b45f860f781264e571064bfee63ac77e468c9171b88688d4352a7",
  "q": 0.271002944828222,
  "comparisons": {
    "B0_legacy": {
      "delta_q": -0.0012055097326350394,
      "ci95": [
        -0.03948949903711191,
        0.03902613170790827
      ]
    },
    "B0_robust_v1": {
      "delta_q": -0.0013121506830156217,
      "ci95": [
        -0.04014998419129901,
        0.03833203745539318
      ]
    }
  },
  "components": 179,
  "bootstrap_samples": 10000,
  "seed": 42,
  "limitations": "Reused development set and post-hoc checkpoint/rule selection; CI excludes training and selection uncertainty; not leaderboard evidence"
}
```

三项规则一起启用，未扫参数。长段表和MT已逐图核验与旧流程一致。短段救援不计为长段检出。
分支数量、尾部、拟合拒绝原因见 summary.json；关键案例及失败原因见 regression_cases.json。
仅生成开发候选，不修改部署、不提交。

## 资源

```json
{
  "seconds": 260.00231367201195,
  "peak_rss": 172932,
  "rss_units": "bytes on macOS; KiB on Linux",
  "cpu_threads": 4,
  "final_pss_kib": 148085
}
```

## 验证解读与关键案例

U1 e22完整修复将FL MAE由5.62809降到4.83867mm，但PA MAE由2.28986升到2.45872°；组合Q为0.27100，略低于原B0的0.27221。两项组件区间均跨0，保持探索性候选，不部署或提交。

- image_2583：e22的无支持PA外推被拒绝，改为长段中位数16.59495°，FL从436.63755降到80.01237mm；没有截断为范围边界。
- image_2412：U1 e14/e22/e40均未通过短段救援。e22有8条合格短段、6条进入一致集合，长度16.31290mm、占比74.78%，但加权MAD=4.73460°超过固定3°，明确保持PA15°/FL70mm。没有为救回这个案例放宽参数。e14/e40的MAD分别4.16622°/5.02176°，同样拒绝。
- 短段救援在U1三个检查点本轮均未触发成功，在B0救回2图。不能声称该组件已改善U1。
- 完整修复的PA保护抵消了一部分FL收益；比之前“只改FL兜底”的事后诊断收益小。三项按既定方案一起启用，此轮不继续调阈值。

## 实现与测试

独立measure_robust入口、缓存评价、单帧CSV导出及Notebook单元已交付。旧measure源码经字节哈希核对保持原样；全部1672个模型—图像组合的长段表与MT逐一核验一致。20项完整修复测试在本机和服务器通过；另有4项链路与5项U1回归在本机通过。CSV端到端测试使用309份合成缓存；未生成真实测试提交。Notebook代码单元语法通过，所有计算开关默认False。

运行260.0秒，4 CPU线程，峰值RSS168.9MiB，最终PSS144.6MiB；复用全部FP32缓存，没有启动训练、下载或环境安装。

服务器：`/data/UMUD_ultrasam/runs/robust_v1_20261115/evaluation`。运行说明：[ROBUST_V1.md](../../../experiments/ultrasam_fasc/ROBUST_V1.md)。Notebook：[UltraSam_FASC_U1.ipynb](../../../notebooks/UltraSam/UltraSam_FASC_U1.ipynb)。
