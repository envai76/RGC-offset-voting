"""All methods, all protocols, one comparison on the external XGB_UNetFuse frames (CPU only, no network is run; minutes).

Methods: the published XGB-UNetFuse (its own saved per-image counts), our OLD and TIER1, the centre-heat-map baseline and fine-tuned Cellpose-SAM
(predicted points saved by `external_xgb_protocol.py run`, file artifacts/external_xgb_protocol/points.pkl; zero-shot Cellpose-SAM too if it was run).
Sets: the split of the BSPC paper: train (737 frames), test (156), evaluation (30, counts only).

Protocols reported side by side
  A. BSPC protocol, detection: one-to-one matching within 40 px, no border rule, J / P / R / F1 as means over images (from protocol_frames.csv; run `external_xgb_protocol.py score` first)
  B. BSPC protocol, counts: AAE and ASE (mean over images; ASE positive = under-estimation, as in the BSPC equations and its train and test files)
  C. Ruler of the RGC paper, cells: strict match 25 px, rescue 45 px, border 35 px, interior-only precision; missed, additional, recall, precision, F1, F2 with animal-level 95% intervals
  D. Count agreement with the manual count, all detections of a frame counted: pooled bias, MAE, MAPE, ICC(2,1), Bland-Altman bias and limits
The published model has no predicted points in its results folder (only counts), so for it only B and D exist; the detection rows A are its published values.
Its per-image counts are read from D:/Opth_project_code_files/XGB_UNetFuse/results/XGB_UNetFuse (train, test and eval workflow csv files); the AAE and ASE recomputed from them are printed
next to the numbers of its Table 6 as a check (the ASE of its evaluation row equals its AAE row, which does not follow from its own file).

Run (environment torch_env):   python external_all_protocols.py
Outputs: artifacts/external_all_protocols/ all_protocols.txt, ruler_cells.csv, counts_all_detections.csv, published_counts_check.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import external_dataset_eval as X          # noqa: E402

bc = X.bc
OUT = HERE / 'artifacts' / 'external_all_protocols'
PROT = HERE / 'artifacts' / 'external_xgb_protocol'
PUB = Path('D:/Opth_project_code_files/XGB_UNetFuse/results/XGB_UNetFuse')
SHAPE = (1400, 1400)
N_BOOT = 3000
NAMES = {'published': 'XGB-UNetFuse (published, trained on train)', 'old': 'Ours, OLD', 'tier1': 'Ours, TIER1', 'centre': 'Centre-heat-map baseline',
         'cp_finetuned': 'Cellpose-SAM fine-tuned', 'cp_zeroshot': 'Cellpose-SAM zero-shot'}
PUB7 = {'train': {'J': .7634, 'P': .8711, 'R': .8603, 'F1': .8632}, 'test': {'J': .7629, 'P': .8704, 'R': .8617, 'F1': .8636}}   # Table 7 of the BSPC paper, Overall
PUB6 = {'train': (7.35, [3.29, 1.84, -4.37]), 'test': (7.71, [1.99, 2.15, -4.14]), 'eval': (5.64, [7.66, 3.15, 5.47])}


def published_counts():
    files = {'train': 'train_workflow/train_cell_counts_workflow_4.csv', 'test': 'test_workflow/test_cell_counts_workflow4.csv', 'eval': 'eval_workflow/eval_cell_counts.csv'}
    rows = []
    for s, f in files.items():
        d = pd.read_csv(PUB / f)
        d.columns = [c.strip() for c in d.columns]
        gt = d['Manual GT Cells'].astype(float)
        if s == 'eval':
            pred = d['Pred_E'].astype(float)                       # the file's difference column of this set has the opposite sign, so the count itself is used
        else:
            pred = gt - d['Difference (gt- pred_e)'].astype(float)  # the paper's final (enhanced) count; Difference = gt - prediction
        rows.append(pd.DataFrame({'image_id': d['Animal Name'].astype(str), 'set': s, 'manual': gt, 'pred': pred}))
    p = pd.concat(rows, ignore_index=True)
    p = p[p.image_id.str[-1].isin(list('123'))]
    return p


def icc21(x, y):
    d = np.column_stack([x, y]).astype(float)
    n, k = d.shape
    g = d.mean()
    msr = k * ((d.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - g) ** 2).sum() / (k - 1)
    mse = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + g) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def count_row(pred, manual):
    pred, manual = np.asarray(pred, float), np.asarray(manual, float)
    e = pred - manual
    rel = 100 * e / manual
    sd = rel.std(ddof=1)
    return {'frames': len(e), 'net': e.sum(), 'pooled_bias_pct': 100 * e.sum() / manual.sum(), 'MAE': np.abs(e).mean(), 'MAPE_pct': np.abs(rel).mean(),
            'ICC': icc21(pred, manual), 'BA_bias_pct': rel.mean(), 'BA_lo_pct': rel.mean() - 1.96 * sd, 'BA_hi_pct': rel.mean() + 1.96 * sd}


def ruler_rows(store, manifest):
    rows = []
    for name, pts_by in store.items():
        for r in manifest.itertuples(index=False):
            if not r.dots_path or r.image_id not in pts_by:
                continue
            gt = np.asarray(bc.extract_dot_points(r.dots_path), float).reshape(-1, 2)
            pts = np.asarray(pts_by[r.image_id], float).reshape(-1, 2)
            m = bc.match_refined(gt, pts, SHAPE)
            rows.append({'method': name, 'image_id': r.image_id, 'animal_id': r.animal_id, 'set': r.split,
                         'TP': len(m['strict_matches']) + len(m['rescue_matches']), 'FN': len(m['unmatched_gt']),
                         'FP': len(m['interior_unmatched_pred']), 'FPb': len(m['border_unmatched_pred'])})
    return pd.DataFrame(rows)


def prf(tp, fn, fp):
    p, r = tp / (tp + fp), tp / (tp + fn)
    f = lambda b: (1 + b * b) * p * r / (b * b * p + r)
    return {'recall': 100 * r, 'precision': 100 * p, 'F1': 100 * f(1), 'F2': 100 * f(2)}


def ruler_summary(fr):
    out = []
    rng = np.random.default_rng(0)
    for (m, s), g in fr.groupby(['method', 'set']):
        by = g.groupby('animal_id')[['TP', 'FN', 'FP']].sum()
        v = by.to_numpy(float)
        point = prf(*v.sum(0))
        boots = [prf(*v[rng.integers(0, len(v), len(v))].sum(0)) for _ in range(N_BOOT)]
        row = {'method': m, 'set': s, 'frames': g.image_id.nunique(), 'cells': int(v[:, 0].sum() + v[:, 1].sum()), 'missed': int(v[:, 1].sum()), 'additional': int(v[:, 2].sum()), **point}
        for k in ('F1', 'F2'):
            row[k + '_lo'], row[k + '_hi'] = np.percentile([b[k] for b in boots], [2.5, 97.5])
        out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import pickle
    store = pickle.load(open(PROT / 'points.pkl', 'rb'))
    manifest = X.build_manifest(Path(X.DEFAULT_ROOT), 'numeric')
    methods = [m for m in NAMES if m in store]
    lines = ['All methods, all protocols, external XGB_UNetFuse frames. Methods with points: ' + ', '.join(methods) + '. Published model: its saved per-image counts.', '']

    # ---- C: ruler of the RGC paper
    fr = ruler_rows({m: store[m] for m in methods}, manifest)
    C = ruler_summary(fr)
    C.to_csv(OUT / 'ruler_cells.csv', index=False)
    lines += ['=== C. Ruler of the RGC paper (strict 25 px, rescue 45 px, border 35 px, interior additional), cells; animal-level 95% intervals ===']
    for s in ('test', 'train'):
        lines.append(f'-- set {s}')
        for r in C[C.set == s].itertuples():
            lines.append(f'{NAMES[r.method]:44s} missed {r.missed:6d} additional {r.additional:6d} recall {r.recall:6.2f} precision {r.precision:6.2f} F1 {r.F1:6.2f} F2 {r.F2:6.2f} [{r.F2_lo:.2f}, {r.F2_hi:.2f}]')
    lines.append('')

    # ---- D: counts, all detections
    pub = published_counts()
    rows = []
    for m in methods:
        for r in manifest.itertuples(index=False):
            if r.image_id in store[m]:
                rows.append({'method': m, 'image_id': r.image_id, 'set': r.split, 'manual': float(r.manual_count), 'pred': float(len(store[m][r.image_id])), 'animal_id': r.animal_id})
    cnt = pd.concat([pd.DataFrame(rows), pub.assign(method='published', animal_id=pub.image_id.str.extract(r'^(\d+)')[0])], ignore_index=True).dropna(subset=['manual'])
    drows = []
    for (m, s), g in cnt.groupby(['method', 'set']):
        drows.append({'method': m, 'set': s, **count_row(g.pred, g.manual)})
    D = pd.DataFrame(drows)
    D.to_csv(OUT / 'counts_all_detections.csv', index=False)
    lines += ['=== D. Count against the manual count, all detections counted ===']
    for s in ('test', 'train', 'eval'):
        lines.append(f'-- set {s}')
        for r in D[D.set == s].itertuples():
            lines.append(f'{NAMES[r.method]:44s} n {r.frames:4d} net {r.net:+8.0f} pooled bias {r.pooled_bias_pct:+6.2f}% MAE {r.MAE:5.1f} MAPE {r.MAPE_pct:5.2f}% ICC {r.ICC:.3f} BA {r.BA_bias_pct:+.2f} ({r.BA_lo_pct:+.1f}, {r.BA_hi_pct:+.1f})')
    lines.append('')

    # ---- A and B from the BSPC-protocol scores
    pf = PROT / 'protocol_frames.csv'
    if pf.exists():
        P = pd.read_csv(pf, dtype={'animal_id': str})
        lines += ['=== A. BSPC protocol, detection (40 px, means over images) and B. BSPC protocol, counts (AAE, ASE positive = under-estimation) ===']
        for s in ('test', 'train'):
            lines.append(f'-- set {s}   published: J {PUB7[s]["J"]:.4f} P {PUB7[s]["P"]:.4f} R {PUB7[s]["R"]:.4f} F1 {PUB7[s]["F1"]:.4f}; AAE {PUB6[s][0]:.2f}; ASE C/M/P {PUB6[s][1]}')
            for m in methods:
                g = P[(P.method == m) & (P['set'] == s)]
                if len(g):
                    lines.append(f'{NAMES[m]:44s} J {g.J.mean():.4f} P {g.P.mean():.4f} R {g.R.mean():.4f} F1 {g.F1.mean():.4f} | AAE {g.AAE.mean():.2f} | ASE ' + ' / '.join(f'{g[g.region == r].ASE.mean():+.2f}' for r in ('Central', 'Middle', 'Peripheral')))
        lines.append('')
    else:
        lines.append('(run external_xgb_protocol.py score first to add the BSPC-protocol blocks A and B)')

    # ---- check of the published counts against Table 6
    chk = ['Published model: AAE and ASE recomputed from its per-image files against its Table 6 (ASE = 100 (gt - pred) / gt, positive = under-estimation)']
    for s in ('train', 'test', 'eval'):
        g = pub[pub['set'] == s]
        aae = (100 * (g.pred - g.manual).abs() / g.manual).mean()
        reg = g.image_id.str[-1]
        ase = {r: (100 * (g.manual - g.pred) / g.manual)[reg == r].mean() for r in '123'}
        chk.append(f'{s:5s} n {len(g):4d} AAE recomputed {aae:.2f} (Table 6: {PUB6[s][0]:.2f}); ASE C/M/P recomputed {ase["1"]:+.2f} / {ase["2"]:+.2f} / {ase["3"]:+.2f} (Table 6: {PUB6[s][1]})')
    (OUT / 'published_counts_check.txt').write_text('\n'.join(chk))
    lines += chk
    (OUT / 'all_protocols.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
