"""Evaluation helpers for 4_ablation_and_external: same ruler as the report (it is imported from 3_baselines/baseline_common.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from rgc_data import ROOT

sys.path.insert(0, str(ROOT / '3_baselines'))
import baseline_common as bc          # noqa: E402  (scoring ruler, manifests, dot extraction)
import rgc_decode as RD               # noqa: E402

COUNT_COLUMNS = ['TP_total', 'FN_missed', 'FP_interior', 'FP_border_ignored', 'predicted_count', 'gt_count']
METRICS = ('recall', 'precision', 'F1', 'F2', 'count_bias_pct')


def tuning_manifest():
    m = bc.manifest_structured1()
    return m[m.role == 'tune'].reset_index(drop=True)


def test_manifest():
    return bc.manifest_structured2()


def run_configs(manifest, net, device, configs, desc='evaluate', progress=True):
    """Run one network over a manifest with several decoder configs. Returns one per-image DataFrame (column `decoder` = config name)."""
    need_tta = any(c.tta for c in configs.values())
    rows = []
    for row in tqdm(list(manifest.itertuples(index=False)), desc=desc, disable=not progress):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        single, averaged = RD.predict_maps(image, net, device, tta=need_tta)
        for name, cfg in configs.items():
            points = RD.decode(averaged if cfg.tta else single, cfg)
            rows.append(bc.score_row(name, row, gt, points, image.shape))
    return pd.DataFrame(rows)


def tune_grid(manifest, net, device, base, grid, desc='tune', progress=True):
    """Pooled metrics for every combination of the grid, on the images of `manifest` (the tuning animals).
    grid keys: mask_threshold, std_factor, peak_distance, merge_factor (lists); missing keys keep the value of `base`."""
    thresholds = grid.get('mask_threshold', [base.mask_threshold])
    stds = grid.get('std_factor', [base.std_factor])
    peak_distances = grid.get('peak_distance', [base.peak_distance])
    merges = grid.get('merge_factor', [base.merge_factor])
    rows = []
    for row in tqdm(list(manifest.itertuples(index=False)), desc=desc, disable=not progress):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        single, averaged = RD.predict_maps(image, net, device, tta=base.tta)
        pred = averaged if base.tta else single
        for mt in thresholds:
            smooth, valid = RD.build_votes(pred, mt, base.use_mask)
            for sd in stds:
                for pk in peak_distances:
                    peaks = RD.find_peaks(smooth, sd, pk, base.local_threshold, base.threshold_window)
                    for mf in merges:
                        cfg = base.but(mask_threshold=mt, std_factor=sd, peak_distance=pk, merge_factor=mf)
                        points = RD.merge_centers_local_radius(peaks, RD.peak_radii(peaks, pred, valid, cfg)) if len(peaks) else peaks
                        m = bc.match_refined(gt, points, image.shape)
                        tp = len(m['strict_matches']) + len(m['rescue_matches'])
                        rows.append({'mask_threshold': mt, 'std_factor': sd, 'peak_distance': pk, 'merge_factor': mf, 'animal_id': row.animal_id,
                                     'TP_total': tp, 'FN_missed': len(m['unmatched_gt']), 'FP_interior': len(m['interior_unmatched_pred']),
                                     'FP_border_ignored': len(m['border_unmatched_pred']), 'predicted_count': len(points), 'gt_count': len(gt)})
    frame = pd.DataFrame(rows)
    keys = ['mask_threshold', 'std_factor', 'peak_distance', 'merge_factor']
    out = [{**dict(zip(keys, k)), **bc.pooled(g)} for k, g in frame.groupby(keys)]
    return pd.DataFrame(out).sort_values('F2', ascending=False).reset_index(drop=True)


def best_config(base, grid_table, column='F2'):
    best = grid_table.loc[grid_table[column].idxmax()]
    return base.but(mask_threshold=float(best.mask_threshold), std_factor=float(best.std_factor),
                    peak_distance=int(best.peak_distance), merge_factor=float(best.merge_factor))


def pooled_table(dfs):
    rows = []
    for name, df in dfs.items():
        rows.append({'method': name, **bc.pooled(df)})
    return pd.DataFrame(rows)


def _metrics_from_sums(s):
    """s: (..., 6) array in COUNT_COLUMNS order -> dict of arrays. Same formulas as baseline_common.pooled."""
    tp, fn, fp, fb, pred, gt = (s[..., i] for i in range(6))
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    f = lambda beta: (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-12)
    return {'recall': 100 * r, 'precision': 100 * p, 'F1': 100 * f(1), 'F2': 100 * f(2), 'count_bias_pct': 100 * (pred - fb - gt) / gt}


def paired_bootstrap(dfs, reference, n_boot=5000, seed=0):
    """Animal-level bootstrap with the SAME resampled animals for every method.
    Returns (values, differences): values = metric with 95% interval per method; differences = method minus `reference`."""
    animals = sorted(set.intersection(*[set(d.animal_id.astype(str).unique()) for d in dfs.values()]))
    per = {}
    for name, d in dfs.items():
        d = d.assign(animal_id=d.animal_id.astype(str))
        per[name] = d.groupby('animal_id')[COUNT_COLUMNS].sum().loc[animals].to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    point = {n: _metrics_from_sums(a.sum(axis=0)) for n, a in per.items()}
    boot = {n: _metrics_from_sums(a[draws].sum(axis=1)) for n, a in per.items()}
    values, diffs = [], []
    for n in dfs:
        for m in METRICS:
            lo, hi = np.percentile(boot[n][m], [2.5, 97.5])
            values.append({'method': n, 'metric': m, 'value': float(point[n][m]), 'lo': float(lo), 'hi': float(hi)})
            if n != reference:
                delta = boot[n][m] - boot[reference][m]
                lo, hi = np.percentile(delta, [2.5, 97.5])
                diffs.append({'method': n, 'reference': reference, 'metric': m, 'difference': float(point[n][m] - point[reference][m]),
                              'lo': float(lo), 'hi': float(hi), 'significant': bool(lo > 0 or hi < 0)})
    return pd.DataFrame(values), pd.DataFrame(diffs)


def per_animal_f1(dfs):
    """F1 of every animal for every method (rows = animals), to count in how many animals one method beats another."""
    table = {}
    for name, d in dfs.items():
        d = d.assign(animal_id=d.animal_id.astype(str))
        table[name] = {a: bc.pooled(g)['F1'] for a, g in d.groupby('animal_id')}
    return pd.DataFrame(table)
