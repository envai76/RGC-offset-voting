"""Jaccard index next to F1 and F2 for every method, on RGC-Structured-2 and on the external XGB_UNetFuse data. Reads existing per-image files only.

For detection with one-to-one matching (the ruler of the paper): TP = matched cells, FN = missed annotated cells, FP = additional interior detections.
    precision P = TP / (TP + FP)      recall R = TP / (TP + FN)
    F1 = 2TP / (2TP + FP + FN)        F2 = 5TP / (5TP + 4FN + FP)
    Jaccard J = TP / (TP + FP + FN)   (= the intersection over union of the sets of annotated and detected cells = critical success index)
J and F1 carry the same information: J = F1 / (2 - F1), so they always rank methods identically; J is always lower than F1. F2 weights missed cells four
times more than additional detections, so it can rank methods differently (it prefers recall). The script prints all three, the distance of F1 and F2 to J,
the rank of every method by each metric, and animal-level 95% intervals (5,000 resamples of animals, seed 0) for J and for the difference TIER1 minus each method.

Run (seconds, no GPU, any environment with pandas and numpy):   python jaccard_report.py
Output: artifacts/jaccard_report/jaccard_table.csv and summary.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'artifacts' / 'jaccard_report'
V3 = ROOT / '2_decoder' / 'artifacts' / 'tier1_refined_calibration' / 'three_way_refined_evaluation_per_image.csv'
CP_ZS = ROOT / '3_baselines' / 'artifacts' / 'cellpose_sam_zero_shot_v2' / 'cellpose_sam_zero_shot_structured2_per_image.csv'
CP_FT = ROOT / '3_baselines' / 'artifacts' / 'cellpose_sam_finetuned_dots_v2' / 'cellpose_sam_finetuned_structured2_per_image.csv'
EXT = HERE / 'artifacts' / 'external_xgb_metrics'
N_BOOT = 5000


def counts(df, tp, fn, fp):
    d = df.assign(animal_id=df.animal_id.astype(str))
    return d.groupby('animal_id')[[tp, fn, fp]].sum()


def load_indomain():
    out = {}
    v3 = pd.read_csv(V3, dtype={'animal_id': str})
    for key, label in (('old', 'Ours, OLD'), ('tier1', 'Ours, TIER1')):
        out[label] = counts(v3[v3.decoder == key], 'TP_total', 'FN_missed', 'FP_interior').to_numpy(float), sorted(v3.animal_id.astype(str).unique())
    zs, ft = pd.read_csv(CP_ZS, dtype={'animal_id': str}), pd.read_csv(CP_FT, dtype={'animal_id': str})
    out['Cellpose-SAM zero-shot'] = counts(zs[zs.decoder == 'cellpose_sam_zs_F2'], 'TP_total', 'FN_missed', 'FP_interior').to_numpy(float), None
    out['Cellpose-SAM fine-tuned'] = counts(ft[ft.decoder == 'cellpose_sam_ft_F2'], 'TP_total', 'FN_missed', 'FP_interior').to_numpy(float), None
    return {k: v[0] for k, v in out.items()}


def load_external():
    frames = [pd.read_csv(p, dtype={'animal_id': str}) for p in (EXT / 'frames.csv', EXT / 'frames_cellpose.csv') if p.exists()]
    f = pd.concat(frames, ignore_index=True).dropna(subset=['dot_count'])
    names = {'old': 'Ours, OLD', 'tier1': 'Ours, TIER1', 'cp_zeroshot': 'Cellpose-SAM zero-shot', 'cp_finetuned': 'Cellpose-SAM fine-tuned'}
    return {names[d]: counts(f[f.decoder == d], 'TP', 'FN', 'FP_interior').to_numpy(float) for d in names if d in set(f.decoder)}


def metrics(s):
    """s: array (..., 3) of [TP, FN, FP] sums -> dict of arrays (percent)."""
    tp, fn, fp = s[..., 0], s[..., 1], s[..., 2]
    p, r = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    return {'recall': 100 * r, 'precision': 100 * p, 'F1': 100 * 2 * tp / (2 * tp + fp + fn), 'F2': 100 * 5 * tp / (5 * tp + 4 * fn + fp),
            'Jaccard': 100 * tp / (tp + fp + fn)}


def report(name, data):
    names = list(data)
    n = len(next(iter(data.values())))
    draws = np.random.default_rng(0).integers(0, n, (N_BOOT, n))
    point = {m: metrics(a.sum(axis=0)) for m, a in data.items()}
    boot = {m: metrics(a[draws].sum(axis=1)) for m, a in data.items()}
    rows, lines = [], [f'==== {name} ({n} animals) ====']
    for m in names:
        p = point[m]
        lo, hi = np.percentile(boot[m]['Jaccard'], [2.5, 97.5])
        rows.append({'dataset': name, 'method': m, 'missed': int(data[m].sum(0)[1]), 'additional': int(data[m].sum(0)[2]), **{k: float(v) for k, v in p.items()},
                     'Jaccard_lo': float(lo), 'Jaccard_hi': float(hi), 'F1_minus_J': float(p['F1'] - p['Jaccard']), 'F2_minus_J': float(p['F2'] - p['Jaccard'])})
    table = pd.DataFrame(rows)
    lines.append(table[['method', 'missed', 'additional', 'recall', 'precision', 'F1', 'F2', 'Jaccard', 'Jaccard_lo', 'Jaccard_hi', 'F1_minus_J', 'F2_minus_J']].round(2).to_string(index=False))
    lines.append('rank of the methods (1 = best): ' + '; '.join(f'{k}: ' + ' > '.join(table.sort_values(k, ascending=False).method) for k in ('Jaccard', 'F1', 'F2')))
    lines.append('identity check, max |J - F1/(2-F1)| in percentage points: %.6f' % float(np.abs(table.Jaccard - 100 * (table.F1 / 100) / (2 - table.F1 / 100)).max()))
    ref = 'Ours, TIER1'
    for m in names:
        if m == ref:
            continue
        for k in ('Jaccard', 'F1', 'F2'):
            d = boot[ref][k] - boot[m][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            lines.append(f'  TIER1 minus {m:24s} {k:8s} {point[ref][k] - point[m][k]:+6.2f} pp  [{lo:+.2f}, {hi:+.2f}]')
    return table, lines


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    tables, text = [], ['Jaccard = TP / (TP + FP + FN) with the matching of the paper; F1 and Jaccard are monotone transforms of each other (J = F1 / (2 - F1)).', '']
    for name, data in (('RGC-Structured-2 (test)', load_indomain()), ('External XGB_UNetFuse (893 frames with dots)', load_external())):
        t, l = report(name, data)
        tables.append(t)
        text += l + ['']
    pd.concat(tables).to_csv(OUT / 'jaccard_table.csv', index=False)
    (OUT / 'summary.txt').write_text('\n'.join(text))
    print('\n'.join(text))
