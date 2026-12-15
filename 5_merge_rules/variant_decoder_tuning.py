"""Fair decoder tuning for the scale-head question, with a wider search than merge_rules.py.

Why: (1) in merge_rules.py every rule chose the lowest radius of its grid (6 px), so the grid was too narrow at the low end;
(2) in the head ablation (4_ablation_and_external notebook 03) `no_scale` was decoded with the decoder tuned for `full` (constant spacing 48 px
=> radius 14.4 px), not with a decoder tuned for itself. Here every network gets its own tuning on the four tuning animals (96 frames, F2),
and the chosen settings are applied once to the 264 test frames (RGC-Structured-2).

Networks (all already trained; no training here):
  method08       original network (EMA epoch 40)        rules: fixed, peak
  full_seed17    control of the head ablation           rules: fixed, peak
  no_scale_seed17 head ablation without the scale head  rules: fixed   (it has no trained scale head)
  optional (--nets ... full_seed101 no_scale_seed101): the same for the seed-101 repeats

Radius: fixed = one radius in pixels (0.5 px = no merging); peak = factor x predicted spacing at the peak (spacing = 5 + 59 s px).
Below 6 px the TIER1 decoder clipped the radius; here the clip is 0.5 to 18 px.

Also, for method08 on the test frames: a one-parameter-at-a-time sensitivity of the TIER1 decoder (reference mask 0.35, vote 1.5 SD,
peak distance 7, factor 0.3).

Run (from this folder):  python variant_decoder_tuning.py            (resumable; each network and each step is saved)
Outputs: artifacts_fair/  (tuned_<net>.json, tuning_grid_<net>.csv, test_per_image_<net>.csv, test_pooled.csv, test_values_with_ci.csv,
         test_differences_vs_full_peak.csv, sensitivity_*.csv, summary.txt)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import merge_rules as MR                                    # noqa: E402  (puts 4_ablation_and_external on the path)
import rgc_data as D                                        # noqa: E402
import rgc_decode as RD                                     # noqa: E402
import rgc_eval as E                                        # noqa: E402
import baseline_common as bc                                # noqa: E402

OUT = HERE / 'artifacts_fair'
V5 = HERE.parent / '4_ablation_and_external' / 'artifacts'
NETS = {
    'method08': (MR.CKPT08, ['fixed', 'peak']),
    'full_seed17': (V5 / 'training' / 'full' / 'latest.pth', ['fixed', 'peak']),
    'no_scale_seed17': (V5 / 'training' / 'no_scale' / 'latest.pth', ['fixed']),
    'full_seed101': (V5 / 'training_seeds' / 'seed101' / 'full' / 'latest.pth', ['fixed', 'peak']),
    'no_scale_seed101': (V5 / 'training_seeds' / 'seed101' / 'no_scale' / 'latest.pth', ['fixed']),
}
DEFAULT_NETS = ['method08', 'full_seed17', 'no_scale_seed17']

GRID = {'mask_threshold': [0.30, 0.35], 'std_factor': [1.0, 1.25, 1.5, 2.0], 'peak_distance': [3, 5, 7]}
FIXED_RADII = [0.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.4]
PEAK_FACTORS = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30]
PARAMS = {'fixed': FIXED_RADII, 'peak': PEAK_FACTORS}
TIER1 = {'mask_threshold': 0.35, 'std_factor': 1.5, 'peak_distance': 7, 'param': 0.30}
SENS = {'mask_threshold': [0.30, 0.45], 'std_factor': [1.0, 1.25, 2.0, 2.5], 'peak_distance': [3, 5, 9], 'param': [0.10, 0.20, 0.40, 0.50]}


def radii(rule, param, peaks, pred):
    n = len(peaks)
    if rule == 'fixed':
        return np.full(n, float(param), np.float32)
    spacing = np.array([D.MIN_SCALE_PX + float(pred['scale'][int(np.clip(round(p[1]), 0, pred['scale'].shape[0] - 1)),
                                                              int(np.clip(round(p[0]), 0, pred['scale'].shape[1] - 1))])
                        * (D.MAX_SCALE_PX - D.MIN_SCALE_PX) for p in peaks], np.float32)
    return np.clip(param * spacing, 0.5, 18.0).astype(np.float32)


def decode(pred, rule, p):
    smooth, valid = RD.build_votes(pred, p['mask_threshold'], True)
    peaks = RD.find_peaks(smooth, p['std_factor'], int(p['peak_distance']), True, 64)
    if len(peaks) == 0:
        return peaks
    return RD.merge_centers_local_radius(peaks, radii(rule, p['param'], peaks, pred))


def load(name, device):
    import rgc_model as M
    return M.load_checkpoint_model(NETS[name][0], device)[0]


def tune(name, device, limit=None):
    done = OUT / f'tuned_{name}.json'
    if done.exists():
        return json.loads(done.read_text())
    rules = NETS[name][1]
    net = load(name, device)
    manifest = E.tuning_manifest()
    if limit:
        manifest = manifest.head(limit)
    sums, t0 = {}, time.time()
    for n, row in enumerate(manifest.itertuples(index=False), 1):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        _, pred = RD.predict_maps(image, net, device, tta=True)
        for mt in GRID['mask_threshold']:
            smooth, valid = RD.build_votes(pred, mt, True)
            for sd in GRID['std_factor']:
                for pk in GRID['peak_distance']:
                    peaks = RD.find_peaks(smooth, sd, pk, True, 64)
                    for rule in rules:
                        for v in PARAMS[rule]:
                            pts = RD.merge_centers_local_radius(peaks, radii(rule, v, peaks, pred)) if len(peaks) else peaks
                            key = (rule, mt, sd, pk, v)
                            sums[key] = sums.get(key, 0) + MR.counts(pts, gt, image.shape)
        print(f'[{name}] tuning frame {n}/{len(manifest)}  {time.time() - t0:.0f} s', flush=True)
    rows = []
    for (rule, mt, sd, pk, v), s in sums.items():
        m = {k: float(x) for k, x in E._metrics_from_sums(s).items()}
        rows.append({'rule': rule, 'mask_threshold': mt, 'std_factor': sd, 'peak_distance': pk, 'param': v,
                     **dict(zip(['TP', 'FN', 'FP_interior', 'FP_border', 'predicted', 'gt'], s)), **m})
    table = pd.DataFrame(rows)
    best = {}
    for rule in rules:
        g = table[table.rule == rule].sort_values(['F2', 'F1'], ascending=False)
        g.to_csv(OUT / f'tuning_grid_{name}_{rule}.csv', index=False)
        b = g.iloc[0]
        best[rule] = {'mask_threshold': float(b.mask_threshold), 'std_factor': float(b.std_factor), 'peak_distance': int(b.peak_distance),
                      'param': float(b.param), 'tuning_F2': float(b.F2), 'tuning_F1': float(b.F1), 'tuning_missed': int(b.FN),
                      'tuning_extra_interior': int(b.FP_interior)}
        grids = {**GRID, 'param': PARAMS[rule]}
        edges = [k for k, vals in grids.items() if best[rule][k] in (min(vals), max(vals))]
        best[rule]['edge_of_grid'] = edges
        print(f'[{name}] {rule}: best {best[rule]}', flush=True)
    if not limit:
        done.write_text(json.dumps(best, indent=2))
    return best


def test(name, best, device, limit=None):
    csv = OUT / f'test_per_image_{name}.csv'
    if csv.exists():
        return pd.read_csv(csv, dtype={'animal_id': str})
    net = load(name, device)
    manifest = E.test_manifest()
    if limit:
        manifest = manifest.head(limit)
    rows, sens_rows, t0 = [], [], time.time()
    for n, row in enumerate(manifest.itertuples(index=False), 1):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        _, pred = RD.predict_maps(image, net, device, tta=True)
        for rule, p in best.items():
            rows.append(bc.score_row(f'{name}|{rule}', row, gt, decode(pred, rule, {k: p[k] for k in TIER1}), image.shape))
        if name == 'method08':                              # sensitivity of the TIER1 decoder, one parameter at a time
            sens_rows.append(bc.score_row('tier1_reference', row, gt, MR.decode(pred, 'peak', TIER1), image.shape))
            for key, vals in SENS.items():
                for v in vals:
                    pts = MR.decode(pred, 'peak', {**TIER1, key: v})
                    sens_rows.append(bc.score_row(f'{key}={v}', row, gt, pts, image.shape))
        print(f'[{name}] test frame {n}/{len(manifest)}  {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    if not limit:
        df.to_csv(csv, index=False)
        if sens_rows:
            pd.DataFrame(sens_rows).to_csv(OUT / 'sensitivity_per_image_method08.csv', index=False)
    return df


def analyse():
    frames = {}
    for f in sorted(OUT.glob('test_per_image_*.csv')):
        df = pd.read_csv(f, dtype={'animal_id': str})
        for d, g in df.groupby('decoder'):
            frames[d] = g.reset_index(drop=True)
    if not frames:
        return
    pooled = E.pooled_table(frames)
    pooled['missed'] = [int(frames[m].FN_missed.sum()) for m in pooled.method]
    pooled['extra_interior'] = [int(frames[m].FP_interior.sum()) for m in pooled.method]
    pooled.to_csv(OUT / 'test_pooled.csv', index=False)
    lines = ['Fair decoder tuning, test = RGC-Structured-2 (cells)', pooled[['method', 'missed', 'extra_interior', 'recall', 'precision', 'F1', 'F2']].round(2).to_string(index=False)]
    for ref in ['full_seed17|peak']:
        if ref in frames and len(frames) > 1:
            values, diffs = E.paired_bootstrap(frames, reference=ref)
            values.to_csv(OUT / 'test_values_with_ci.csv', index=False)
            diffs.to_csv(OUT / 'test_differences_vs_full_peak.csv', index=False)
            lines += ['', f'Differences against {ref} (animal-level 95% interval): see test_differences_vs_full_peak.csv']
    for f in sorted(OUT.glob('tuned_*.json')):
        lines += ['', f.name, f.read_text()]
    sp = OUT / 'sensitivity_per_image_method08.csv'
    if sp.exists():
        s = pd.read_csv(sp, dtype={'animal_id': str})
        dfs = {d: g.reset_index(drop=True) for d, g in s.groupby('decoder')}
        tab = E.pooled_table(dfs)
        tab['missed'] = [int(dfs[m].FN_missed.sum()) for m in tab.method]
        tab['extra_interior'] = [int(dfs[m].FP_interior.sum()) for m in tab.method]
        tab.to_csv(OUT / 'sensitivity_method08_pooled.csv', index=False)
        values, diffs = E.paired_bootstrap(dfs, reference='tier1_reference')
        diffs.to_csv(OUT / 'sensitivity_method08_differences.csv', index=False)
        lines += ['', 'Sensitivity of the TIER1 decoder on method 08 (test, one parameter at a time)',
                  tab[['method', 'missed', 'extra_interior', 'recall', 'precision', 'F1', 'F2']].round(2).to_string(index=False)]
    (OUT / 'summary.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nets', nargs='+', default=DEFAULT_NETS)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--analyse_only', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.analyse_only:
        dev = MR.get_device(False)
        for name in a.nets:
            best = tune(name, dev, a.limit)
            test(name, best, dev, a.limit)
    analyse()
