"""Evaluate robust_v1 against frozen legacy references; export single-frame CSVs."""
import _bootstrap  # noqa: F401
import argparse
import csv
import json
import resource
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from audit_chain import G, find_map, label, load_map, sha
from val_segment_gap import table, match, angdiff

ARMS = ('B0_e40', 'U1_e14', 'U1_e22', 'U1_e40')
RANGES = dict(pa_deg=(5., 45.), fl_mm=(30., 200.), mt_mm=(10., 50.))


def clean(value):
    """Explicit JSON null for invalid per-segment intersections, never NaN JSON."""
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.bool_): return bool(value)
    return value


def write(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def pss_kib():
    path = Path('/proc/self/smaps_rollup')
    if not path.exists(): return None
    return sum(int(line.split()[1]) for line in path.read_text().splitlines() if line.startswith('Pss:'))


def legacy_quality(m):
    S = m['segs']
    good = len(S) and np.any(np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300))
    return dict(policy='legacy', pa_source=('depth_fit' if len(S) >= 5 and np.ptp(S[:, 0]) >= .2
                else 'long_median') if len(S) else 'constant',
                fl_source=('intersection' if good else 'legacy_sine') if len(S) else 'constant',
                long_count=len(S), reason=None if len(S) else 'no_long_segments_or_apo')


def summarize(rr):
    pa = float(np.mean([r['pa_error'] for r in rr])); fl = float(np.mean([r['fl_error'] for r in rr]))
    result = dict(images=len(rr), pa_mae=pa, fl_mae=fl, q=(pa / 6 + fl / 12) / 3,
                  pa_p95=float(np.quantile([r['pa_error'] for r in rr], .95)),
                  fl_p95=float(np.quantile([r['fl_error'] for r in rr], .95)),
                  max_fl=max(r['fl_mm'] for r in rr),
                  gt_failures=sum(not r['gt_ok'] for r in rr),
                  constant_fl=sum(r['quality']['fl_source'] == 'constant' for r in rr),
                  no_long_segments=sum(r['quality']['long_count'] == 0 for r in rr))
    for key in ('angle_error', 'detection', 'extra'):
        values = [r[key] for r in rr if r[key] is not None]
        result[key] = float(np.mean(values)) if values else None
        result[key + '_count'] = len(values)
    result['branches'] = {}
    for branch in sorted({r['quality']['fl_source'] for r in rr}):
        sub = [r for r in rr if r['quality']['fl_source'] == branch]
        result['branches'][branch] = dict(images=len(sub),
            pa_mae=float(np.mean([r['pa_error'] for r in sub])),
            fl_mae=float(np.mean([r['fl_error'] for r in sub])),
            max_fl_error=max(r['fl_error'] for r in sub))
    result['pa_sources'] = dict(Counter(r['quality']['pa_source'] for r in rr))
    result['fit_rejections'] = dict(Counter(r['quality']['pa_fit']['reject_reason'] for r in rr
        if r['quality'].get('pa_fit') and r['quality']['pa_fit']['reject_reason']))
    return result


def select_candidate(records, metadata):
    by = {(a, p): [r for r in records if r['arm'] == a and r['policy'] == p]
          for a in ARMS for p in ('legacy', 'robust_v1')}
    scores = {a: summarize(by[a, 'robust_v1'])['q'] for a in ARMS[1:]}
    chosen = min(scores, key=lambda a: (scores[a], ARMS.index(a)))
    candidate = by[chosen, 'robust_v1']
    ids = [r['image_id'] for r in candidate]
    if len(ids) != 418 or len(set(ids)) != 418: raise ValueError('Incomplete paired evaluation')
    components, codes = np.unique([r['component_id'] for r in candidate], return_inverse=True)
    if len(components) != 179: raise ValueError('Expected 179 fixed similarity components')
    counts = np.bincount(codes)
    draws = np.random.default_rng(42).integers(0, len(counts), size=(10000, len(counts)))
    comparisons = {}
    for policy in ('legacy', 'robust_v1'):
        baseline = by['B0_e40', policy]
        if [r['image_id'] for r in baseline] != ids: raise ValueError('Unpaired IDs')
        delta = np.array([(u['pa_error'] - b['pa_error']) / 18 +
                          (u['fl_error'] - b['fl_error']) / 36 for u, b in zip(candidate, baseline)])
        sums = np.bincount(codes, weights=delta)
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        comparisons['B0_' + policy] = dict(delta_q=float(delta.mean()),
                                          ci95=np.quantile(boot, [.025, .975]).tolist())
    gain = all(v['delta_q'] < 0 for v in comparisons.values())
    status = ('worth_replication' if all(v['ci95'][1] < 0 for v in comparisons.values())
              else 'exploratory_gain') if gain else 'no_development_gain'
    return dict(status=status, arm=chosen, checkpoint=metadata['assets'][chosen]['checkpoint'],
                checkpoint_sha256=metadata['assets'][chosen]['checkpoint_sha256'],
                apo_checkpoint_sha256=metadata['apo_checkpoint_sha256'], q=scores[chosen],
                comparisons=comparisons, components=179, bootstrap_samples=10000, seed=42,
                limitations='Reused development set and post-hoc checkpoint/rule selection; CI excludes training and selection uncertainty; not leaderboard evidence')


def ensure_maps(a, rr):
    """Reuse every existing FP32 map. Reconstruct only missing maps in the new output."""
    with (a.maps_root / 'inference.json').open() as f: metadata = json.load(f)
    assets = {r['name']: r for r in metadata['runs']}
    paths = {}
    for arm in ARMS:
        missing = []
        for r in rr:
            path = a.maps_root / arm / (r['image_id'] + '.npy')
            if path.is_file(): paths[arm, r['image_id']] = path
            else: missing.append(r)
        if not missing: continue
        # Lazy CUDA imports; the ordinary cached evaluation is CPU-only.
        import torch
        from data import Images
        from run import restore
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(f'Missing {len(missing)} maps for {arm}; CUDA bf16 required to reconstruct')
        torch.set_num_threads(4)
        checkpoint = Path(assets[arm]['checkpoint'])
        if sha(checkpoint) != assets[arm]['checkpoint_sha256']: raise ValueError('Checkpoint hash mismatch')
        model, ck = restore(checkpoint)
        folder = a.out / 'reconstructed' / arm; folder.mkdir(parents=True, exist_ok=False)
        for r in missing:
            x, _, _ = Images(a.root, [r])[0]
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                p = model(x[None].cuda()).float().sigmoid()[0, 0].cpu().numpy()
            path = folder / (r['image_id'] + '.npy')
            with path.open('xb') as f: np.save(f, p)
            paths[arm, r['image_id']] = path
        del model, ck; torch.cuda.empty_cache()
    for arm in ARMS:
        expected_arm = 'B0' if arm == 'B0_e40' else 'U1'
        expected_epoch = int(arm.split('_e')[1])
        if assets[arm]['arm'] != expected_arm or assets[arm]['epoch'] != expected_epoch:
            raise ValueError('Unexpected cache/checkpoint metadata')
    return paths, assets


def evaluate(a):
    begin = time.monotonic(); cv2.setNumThreads(4)
    manifest = a.root / 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
    if sha(manifest) != '4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4':
        raise ValueError('Unexpected manifest')
    with manifest.open() as f:
        rr = [r for r in csv.DictReader(f) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    if len(rr) != 418 or len({r['image_id'] for r in rr}) != 418: raise ValueError('Expected 418 unique images')
    paths, assets = ensure_maps(a, rr)
    apo_source = sha(a.apo_checkpoint)
    metadata = dict(policy=G.ROBUST_V1, assets=assets, apo_checkpoint_sha256=apo_source,
                    manifest_sha256=sha(manifest), geometry_sha256=sha(Path(G.__file__)),
                    probability_precision='float32', reference='frozen legacy 007, all 418 rows')
    write(a.out / 'config.json', metadata)
    records = []
    with (a.out / 'per_image.jsonl').open('x') as output:
        for index, r in enumerate(rr, 1):
            if sha(a.root / r['mask_path']) != r['mask_sha256']: raise ValueError('Mask hash mismatch')
            ap = find_map(a.apo_maps, r['image_id'])
            with np.load(ap) as z:
                if str(z['source_sha256'].item()) != apo_source: raise ValueError('APO provenance mismatch')
            apo = cv2.resize(load_map(ap, 'apo'), (512, 512), interpolation=cv2.INTER_LINEAR)
            apo_hash = sha(ap)
            y = label(a.root / r['mask_path'], (512, 512))
            gt = G.measure(apo, y, .09, .09, pa_at=.9, fl_mode='extend_centre', fl_factor=.9)
            curves = G.aponeuroses(apo, .09, .09)
            gt_table = table(apo, y, *curves) if curves is not None else None
            for arm in ARMS:
                path = paths[arm, r['image_id']]
                native = np.load(path)
                if native.dtype != np.float32 or native.shape != (512, 768): raise ValueError('Expected FP32 512x768 cache')
                if not np.isfinite(native).all() or native.min() < 0 or native.max() > 1: raise ValueError('Invalid probability')
                p = cv2.resize(native, (512, 512), interpolation=cv2.INTER_LINEAR)
                old = G.measure(apo, p, .09, .09, pa_at=.9, fl_mode='extend_centre', fl_factor=.9)
                new = G.measure_robust(apo, p, .09, .09)
                if old['mt_mm'] != new['mt_mm']: raise ValueError('MT changed')
                np.testing.assert_allclose(old['segs'], new['segs'], rtol=0, atol=1e-10, equal_nan=True)
                structure = dict(detection=None, angle_error=None, extra=None)
                if curves is not None:
                    pred_table = table(apo, p, *curves); pairs = match(gt_table, pred_table)
                    structure.update(detection=len(pairs) / len(gt_table) if len(gt_table) else None,
                        angle_error=float(np.mean([angdiff(pred_table[j, 2], gt_table[i, 2]) for i, j in pairs.items()])) if pairs else None,
                        extra=len(pred_table) - len(pairs))
                for policy, m in [('legacy', old), ('robust_v1', new)]:
                    if not np.isfinite([m['pa_deg'], m['fl_mm'], m['mt_mm']]).all(): raise ValueError('Nonfinite measurement')
                    row = dict(image_id=r['image_id'], component_id=r['component_id'], arm=arm, policy=policy,
                        probability_sha256=sha(path), apo_sha256=apo_hash,
                        pa_deg=m['pa_deg'], fl_mm=m['fl_mm'], mt_mm=m['mt_mm'],
                        pa_error=abs(m['pa_deg'] - gt['pa_deg']), fl_error=abs(m['fl_mm'] - gt['fl_mm']),
                        reference_pa=gt['pa_deg'], reference_fl=gt['fl_mm'], gt_ok=gt['ok'], pred_ok=m['ok'],
                        quality=m.get('quality') or legacy_quality(m), segs=m['segs'], **structure)
                    row = clean(row)
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); records.append(row)
            if index % 50 == 0: print(json.dumps(dict(images=index, seconds=time.monotonic() - begin)), flush=True)
    summaries = {arm: {policy: summarize([r for r in records if r['arm'] == arm and r['policy'] == policy])
                       for policy in ('legacy', 'robust_v1')} for arm in ARMS}
    selection = select_candidate(records, metadata)
    profiling = dict(seconds=time.monotonic() - begin,
                     peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     rss_units='bytes on macOS; KiB on Linux', cpu_threads=4,
                     final_pss_kib=pss_kib())
    write(a.out / 'summary.json', dict(arms=summaries, resources=profiling))
    write(a.out / 'selection.json', selection)
    cases = [r for r in records if r['image_id'] in ('image_2412.tif', 'image_2583.tif')]
    write(a.out / 'regression_cases.json', cases)
    lines = ['# robust_v1 完整修复验证', '', '固定标签侧007参考，全部418图；以下为未截断的开发代理，不是官方成绩。', '',
             '| 模型 | 流程 | PA MAE | FL MAE | Q | 常数FL图数 |', '|---|---|---:|---:|---:|---:|']
    for arm in ARMS:
        for policy, s in summaries[arm].items():
            lines.append(f"| {arm} | {policy} | {s['pa_mae']:.5f} | {s['fl_mae']:.5f} | {s['q']:.5f} | {s['constant_fl']} |")
    lines += ['', '## 候选', '', '```json', json.dumps(selection, ensure_ascii=False, indent=2), '```', '',
              '三项规则一起启用，未扫参数。长段表和MT已逐图核验与旧流程一致。短段救援不计为长段检出。',
              '分支数量、尾部、拟合拒绝原因见 summary.json；关键案例及失败原因见 regression_cases.json。',
              '仅生成开发候选，不修改部署、不提交。', '', '## 指定案例', '']
    for row in cases:
        if row['policy'] != 'robust_v1' or row['arm'] != selection['arm']: continue
        q = row['quality']
        lines += [f"### {row['image_id']} / {row['arm']}", '',
                  f"PA={row['pa_deg']:.5f}°，FL={row['fl_mm']:.5f}mm；来源为 {q['pa_source']} / {q['fl_source']}。", '',
                  '```json', json.dumps(q, ensure_ascii=False, indent=2), '```', '']
    lines += ['## 资源', '', '```json', json.dumps(profiling, indent=2), '```']
    (a.out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(selection=selection, resources=profiling)), flush=True)


def csv_values(m):
    values = {k: float(np.clip(m[k], *bounds)) for k, bounds in RANGES.items()}
    return {k: f'{v:.3f}' for k, v in values.items()}, [k for k in RANGES if values[k] != m[k]]


def export(a):
    selection = json.loads(a.selection.read_text())
    if selection['status'] not in ('exploratory_gain', 'worth_replication'):
        raise ValueError('No development gain: candidate export is disabled')
    source = json.loads((a.cache_dir / 'export.json').read_text())
    if source['fasc_sha256'] != selection['checkpoint_sha256'] or source['apo_sha256'] != selection['apo_checkpoint_sha256']:
        raise ValueError('Cache does not belong to the selected FASC/APO checkpoint')
    files = sorted(a.cache_dir.glob('*.npz'))
    if len(files) != 309 or source['count'] != 309: raise ValueError('Expected all 309 test images')
    with a.scale_table.open() as f: scales = list(csv.DictReader(f))
    scale_by_id = {r['image_id']: r for r in scales}
    if len(scale_by_id) != len(scales): raise ValueError('Duplicate scale IDs')
    with (a.out / 'submission.csv').open('x') as f, (a.out / 'preclip.jsonl').open('x') as detail:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'pa_deg', 'fl_mm', 'mt_mm']); writer.writeheader()
        for path in files:
            name = path.name[:-4]
            with np.load(path) as z:
                if str(z['source_sha256'].item()) != selection['apo_checkpoint_sha256']: raise ValueError('APO hash mismatch')
                apo, fasc = z['apo'].astype(np.float32), z['fasc'].astype(np.float32)
                h0, w0 = map(int, z['shape'])
            s = scale_by_id[name]; sx, sy = float(s['sx']), float(s['sy'])
            if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0: raise ValueError('Invalid scale')
            h, w = apo.shape
            if fasc.shape != apo.shape: fasc = cv2.resize(fasc, (w, h), interpolation=cv2.INTER_LINEAR)
            mx, my = (w0 / w) / sx, (h0 / h) / sy
            new = G.measure_robust(apo, fasc, mx, my)
            old = G.measure(apo, fasc, mx, my, pa_at=.9, fl_mode='extend_centre', fl_factor=.9)
            if old['mt_mm'] != new['mt_mm']: raise ValueError('MT changed at export')
            if not np.isfinite([new[k] for k in RANGES]).all(): raise ValueError('Nonfinite export')
            values, clipped = csv_values(new)
            writer.writerow(dict(image_id=name, **values))
            detail.write(json.dumps(clean(dict(image_id=name, **{k:new[k] for k in RANGES},
                quality=new['quality'], clipped_fields=clipped)), ensure_ascii=False, allow_nan=False) + '\n')
    write(a.out / 'export.json', dict(policy='robust_v1', images=309, selection=selection,
          scale_sha256=sha(a.scale_table), temporal_pooling=False, submitted=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ev = sub.add_parser('evaluate')
    ev.add_argument('--root', type=Path, required=True)
    ev.add_argument('--maps-root', type=Path, required=True)
    ev.add_argument('--apo-maps', type=Path, required=True)
    ev.add_argument('--apo-checkpoint', type=Path, required=True)
    ex = sub.add_parser('export')
    ex.add_argument('--cache-dir', type=Path, required=True)
    ex.add_argument('--scale-table', type=Path, required=True)
    ex.add_argument('--selection', type=Path, required=True)
    for p in (ev, ex): p.add_argument('--out', type=Path, required=True)
    a = parser.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    try: evaluate(a) if a.command == 'evaluate' else export(a)
    except Exception as error:
        write(a.out / 'failure.json', dict(type=type(error).__name__, message=str(error))); raise


if __name__ == '__main__': main()
