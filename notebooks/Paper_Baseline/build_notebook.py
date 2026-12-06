from pathlib import Path
import json

here = Path(__file__).resolve().parent
root = here.parents[1]
nb = json.loads((root / 'notebooks/V5/V5_Hybrid_CNN_Transformer.ipynb').read_text())

def edit(i, old, new):
    text = ''.join(nb['cells'][i]['source'])
    if old not in text:
        raise ValueError(f'Missing source in cell {i}: {old}')
    nb['cells'][i]['source'] = text.replace(old, new).splitlines(keepends=True)

nb['cells'][0]['source'] = [
    '# 论文架构基线：Hybrid CNN–Transformer 肌束分割\n',
    '按论文公开描述构建；未公开的结构细节和跨领域训练设置见 README，不能声称完全复现。\n']
edit(1, "RUN_ID = 'experiment_001'  # 重新运行实验时修改名称，已有训练/推理目录不会覆盖", "RUN_ID = 'paper_baseline_001'  # 每次运行更换实验名")
edit(1, "V5 = ROOT / 'notebooks/V5'\nRUN_ID = 'hybrid_fasc_003'\nRUN = V5 / 'runs' / RUN_ID", "RUN = ROOT / 'notebooks/Paper_Baseline/runs' / RUN_ID")
nb['cells'][6]['source'] = (here / 'model.py').read_text().splitlines(keepends=True)
edit(9, 'hybrid_fasc_v5', 'hybrid_fasc_paper_baseline')
edit(10, "'v5'", "'paper'")
edit(10, "result=[]\n for name,model in models.items():", "result=[]\n prob_dir=RUN/'validation_probabilities'\n prob_dir.mkdir(exist_ok=False)\n for name,model in models.items():")
edit(10, "p=model(imagenet(x.repeat(1,3,1,1)) if name=='v4' else fasc_normalize(x)).sigmoid()[0,0].cpu().numpy()>.5;y=y[0].numpy()>0", "prob=model(imagenet(x.repeat(1,3,1,1)) if name=='v4' else fasc_normalize(x)).sigmoid()[0,0].cpu().numpy()\n    if name=='paper': np.save(prob_dir/(r['image_id']+'.npy'),prob.astype(np.float16))\n    p=prob>.5;y=y[0].numpy()>0")
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['execution_count'] = None
        c['outputs'] = []
out = here / 'Paper_Baseline.ipynb'
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
print(out)
