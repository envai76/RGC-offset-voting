"""Our networks on the external XGB_UNetFuse frames, scored with the PROTOCOL OF THE XGB-UNetFuse PAPER (Gharaei, Yarahmadi et al., Biomed. Signal Process. Control 129, 111344),
so that a reviewer can put our table next to Tables 6 and 7 of that paper.

What the paper does (Sections 6.6, 6.7, 8.5 and Tables 6 and 7) and what is reproduced here:
  * regions: the last character of the file name, 1 = Central, 2 = Middle, 3 = Peripheral; sets: its own split train (737 frames), test (156), evaluation (30, counts only)
  * count error against the MANUAL count Cgt, predicted count Cpred = all detections of the frame (no border rule):
        AAE_i = 100 |Cgt - Cpred| / Cgt          ASE_i = 100 (Cgt - Cpred) / Cgt        (positive ASE = under-estimation, Section 8.5)
        AAE / ASE of a region or set = mean over its images; "Total (AAE)" = mean over all images of the set        (Table 6)
  * detection quality (Table 7): one-to-one matching of predicted and annotated centroids with a distance tolerance d = 40 pixels, no border exclusion,
        J = TP / (TP + FP + FN), precision, recall, F1 per image, averaged over the images of a region / of the set (their Jaccard is not F1 / (2 - F1) of the
        pooled counts, which points to a mean over images; the pooled version is printed as well). The matching algorithm of the paper is not described:
        the main result uses an optimal assignment (maximum number of pairs within 40 px, then minimum total distance), a greedy nearest-first assignment is given as a check.
Nothing is re-tuned: the networks and the decoders are those frozen on RGC-Structured-2.  Cellpose-SAM uses its F2-frozen settings.

Run (environment torch_env; GPU only for step 1; about 35 min for our network, about 40 min per Cellpose model; resumable):
    python external_xgb_protocol.py run --methods old tier1             # step 1a: predicted points of our network (saved, no images)
    python external_xgb_protocol.py run --methods cp_zeroshot cp_finetuned      # step 1b (optional)
    python external_xgb_protocol.py score                                # step 2: tables (seconds, no GPU)
Outputs in artifacts/external_xgb_protocol/: points.pkl, protocol_frames.csv, table6_counts.csv, table7_detection.csv, comparison.txt, tables.tex
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / 'artifacts' / 'external_xgb_protocol'
POINTS = OUT / 'points.pkl'
D_TOL = 40.0
REGIONS = {'1': 'Central', '2': 'Middle', '3': 'Peripheral'}
LABELS = {'old': 'Ours, OLD (no training on these data)', 'tier1': 'Ours, TIER1 (no training on these data)', 'centre': 'Centre-heat-map baseline (CenterNet-style)',
          'cp_zeroshot': 'Cellpose-SAM zero-shot', 'cp_finetuned': 'Cellpose-SAM fine-tuned on RGC-Structured-2'}

# ---- published numbers of XGB-UNetFuse (Tables 6 and 7 of the paper); order Central, Middle, Peripheral, then Total / Overall
PUB6 = {  # AAE (3 regions), ASE (3 regions), Total AAE
    'train': ([6.42, 7.40, 8.17], [3.29, 1.84, -4.369], 7.35),
    'test': ([10.32, 6.28, 6.75], [1.99, 2.15, -4.14], 7.71),
    'eval': ([7.66, 3.15, 5.47], [7.66, 3.15, 5.47], 5.64)}
PUB7 = {  # (J, P, R, F1) for Central, Middle, Peripheral, Overall
    'train': [(0.7691, 0.8865, 0.8529, 0.8676), (0.7682, 0.8816, 0.8564, 0.8665), (0.7534, 0.8461, 0.8712, 0.8558), (0.7634, 0.8711, 0.8603, 0.8632)],
    'test': [(0.7416, 0.8701, 0.8377, 0.8493), (0.7776, 0.8864, 0.8636, 0.8737), (0.7676, 0.8542, 0.8820, 0.8664), (0.7629, 0.8704, 0.8617, 0.8636)]}
PUB7_OTHERS = {'U-Net': {'train': (0.7659, 0.8615, 0.8751, 0.8642), 'test': (0.7642, 0.8592, 0.8765, 0.8639)},
               'Light-U-Net': {'train': (0.7248, 0.8846, 0.8035, 0.8378), 'test': (0.7261, 0.8839, 0.8069, 0.8390)}}


# ------------------------------------------------------------------ step 1: predicted points
def load_points():
    return pickle.load(open(POINTS, 'rb')) if POINTS.exists() else {}


def save_points(store):
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(store, open(POINTS, 'wb'))


def run(methods, limit, root, animal_key):
    import torch
    from tqdm.auto import tqdm
    import external_dataset_eval as X
    bc = X.bc
    manifest = X.build_manifest(Path(root), animal_key)
    store = load_points()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ours = [m for m in methods if m in ('old', 'tier1')]
    if ours:
        import rgc_decode as RD
        import rgc_model as M
        todo = [r for r in manifest.itertuples(index=False) if any(r.image_id not in store.get(m, {}) for m in ours)]
        todo = todo[:limit] if limit else todo
        print('our network:', len(todo), 'frames to do')
        if todo:
            net = M.load_checkpoint_model(X.CKPT08, device)[0]
            cfgs = {k: v for k, v in X.configs().items() if k in ours}
            need_tta = any(c.tta for c in cfgs.values())
            for n, r in enumerate(tqdm(todo, desc='our network'), 1):
                gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
                image = X.read_red(r.raw_path, gt)
                single, averaged = RD.predict_maps(image, net, device, tta=need_tta)
                for name, cfg in cfgs.items():
                    store.setdefault(name, {})[r.image_id] = np.asarray(RD.decode(averaged if cfg.tta else single, cfg), dtype=np.float32)
                if n % 50 == 0 or n == len(todo):
                    save_points(store)
            del net
    if 'centre' in methods:      # centre-heat-map baseline: network trained with only the centre head, peaks with the thresholds tuned on the tuning animals
        import json
        import centre_heatmap_baseline as CH
        todo = [r for r in manifest.itertuples(index=False) if r.image_id not in store.get('centre', {})]
        todo = todo[:limit] if limit else todo
        print('centre-heat-map baseline:', len(todo), 'frames to do')
        if todo:
            tuned = json.loads((CH.OUT / 'tuned.json').read_text())
            net = CH.load_net(device)
            for n, r in enumerate(tqdm(todo, desc='centre heat map'), 1):
                gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
                image = X.read_red(r.raw_path, gt)
                store.setdefault('centre', {})[r.image_id] = CH.decode_heat(CH.heat_map(image, net, device), tuned['threshold'], tuned['peak_distance'])
                if n % 50 == 0 or n == len(todo):
                    save_points(store)
            del net
            torch.cuda.empty_cache()
    cps = [m for m in methods if m.startswith('cp_')]
    if cps:
        import external_cellpose as EC
        ch = EC.ch
        for name in cps:
            weights, (flow_t, cp_t) = EC.MODELS[name]
            todo = [r for r in manifest.itertuples(index=False) if r.image_id not in store.get(name, {})]
            todo = todo[:limit] if limit else todo
            print(f'{name}: {len(todo)} frames to do')
            if not todo:
                continue
            model = ch.load_model(weights)
            for n, r in enumerate(tqdm(todo, desc=name), 1):
                gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
                image = X.read_red(r.raw_path, gt)
                dP, cp = ch.run_network(model, image)
                store.setdefault(name, {})[r.image_id] = np.asarray(bc.mask_centroids(ch.to_masks(model, dP, cp, flow_t, cp_t)), dtype=np.float32)
                if n % 50 == 0 or n == len(todo):
                    save_points(store)
            del model
            torch.cuda.empty_cache()
    save_points(store)
    print('points saved in', POINTS)


# ------------------------------------------------------------------ step 2: scoring
def match_optimal(gt, pred, d=D_TOL):
    """maximum number of one-to-one pairs within d pixels, ties broken by the smallest total distance"""
    if len(gt) == 0 or len(pred) == 0:
        return 0
    tree = cKDTree(pred)
    near = tree.query_ball_point(gt, d)
    if not any(len(n) for n in near):
        return 0
    cost = np.full((len(gt), len(pred)), 1e6)
    for i, js in enumerate(near):
        for j in js:
            cost[i, j] = float(np.hypot(*(gt[i] - pred[j])))
    r, c = linear_sum_assignment(cost)
    return int((cost[r, c] <= d).sum())


def match_greedy(gt, pred, d=D_TOL):
    if len(gt) == 0 or len(pred) == 0:
        return 0
    tree = cKDTree(pred)
    pairs = sorted((float(np.hypot(*(gt[i] - pred[j]))), i, j) for i, js in enumerate(tree.query_ball_point(gt, d)) for j in js)
    used_g, used_p, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            tp += 1
    return tp


def prf(tp, n_gt, n_pred):
    fp, fn = n_pred - tp, n_gt - tp
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return {'J': tp / (tp + fp + fn) if (tp + fp + fn) else 1.0, 'P': p, 'R': r, 'F1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0}


def score(root, animal_key):
    import external_dataset_eval as X
    bc = X.bc
    manifest = X.build_manifest(Path(root), animal_key)
    store = load_points()
    rows = []
    for name, pts_by_img in store.items():
        for r in manifest.itertuples(index=False):
            if r.image_id not in pts_by_img:
                continue
            pts = pts_by_img[r.image_id]
            cgt, cpred = float(r.manual_count), len(pts)
            row = {'method': name, 'image_id': r.image_id, 'animal_id': r.animal_id, 'set': r.split, 'region': REGIONS.get(r.image_id[-1], '?'),
                   'manual_count': cgt, 'predicted_count': cpred, 'AAE': 100 * abs(cgt - cpred) / cgt, 'ASE': 100 * (cgt - cpred) / cgt}
            if r.dots_path:
                gt = np.asarray(bc.extract_dot_points(r.dots_path), dtype=float).reshape(-1, 2)
                p = np.asarray(pts, dtype=float).reshape(-1, 2)
                for tag, fn in (('', match_optimal), ('greedy_', match_greedy)):
                    tp = fn(gt, p)
                    row[tag + 'TP'] = tp
                    row.update({tag + k: v for k, v in prf(tp, len(gt), len(p)).items()})
                row['n_gt'], row['n_pred'] = len(gt), len(p)
            rows.append(row)
        print(name, 'scored')
    fr = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    fr.to_csv(OUT / 'protocol_frames.csv', index=False)
    return fr


def boot_ci(df, fn, n_boot=2000, seed=0):
    animals = df.animal_id.unique()
    groups = {a: g for a, g in df.groupby('animal_id')}
    rng = np.random.default_rng(seed)
    vals = [fn(pd.concat([groups[a] for a in rng.choice(animals, len(animals))])) for _ in range(n_boot)]
    return np.percentile(vals, [2.5, 97.5])


def tables(fr):
    t6, t7, lines = [], [], []
    lines.append('Protocol of the XGB-UNetFuse paper. Ours: frozen network, NOT trained on these data. Published rows: trained on the train frames of this data set.')
    lines.append('ASE sign as in the paper (positive = under-estimation, Cgt - Cpred).')
    for name in [m for m in LABELS if m in set(fr.method)]:
        f = fr[fr.method == name]
        for s in ('train', 'test', 'eval'):
            g = f[f['set'] == s]
            if not len(g):
                continue
            row = {'method': name, 'set': s, 'frames': len(g)}
            for reg in ('Central', 'Middle', 'Peripheral'):
                row['AAE_' + reg], row['ASE_' + reg] = g[g.region == reg].AAE.mean(), g[g.region == reg].ASE.mean()
            row['AAE_total'] = g.AAE.mean()
            lo, hi = boot_ci(g, lambda d: d.AAE.mean())
            row['AAE_total_lo'], row['AAE_total_hi'] = lo, hi
            t6.append(row)
            if s != 'eval':
                for scope, h in [(reg, g[g.region == reg]) for reg in ('Central', 'Middle', 'Peripheral')] + [('Overall', g)]:
                    r7 = {'method': name, 'set': s, 'scope': scope, 'frames': len(h)}
                    for tag in ('', 'greedy_'):
                        for k in ('J', 'P', 'R', 'F1'):
                            r7[tag + k] = h[tag + k].mean()
                    tp, ng, npd = h.TP.sum(), h.n_gt.sum(), h.n_pred.sum()
                    r7.update({'pooled_' + k: v for k, v in prf(tp, ng, npd).items()})
                    if scope == 'Overall':
                        for k in ('J', 'F1'):
                            r7[k + '_lo'], r7[k + '_hi'] = boot_ci(h, lambda d, k=k: d[k].mean())
                    t7.append(r7)
    T6, T7 = pd.DataFrame(t6), pd.DataFrame(t7)
    T6.to_csv(OUT / 'table6_counts.csv', index=False)
    T7.to_csv(OUT / 'table7_detection.csv', index=False)
    lines += ['', '=== TABLE 6 (count error, % of manual count; mean over images) ===',
              f'{"method":42s} {"set":5s} {"n":>4s} | AAE C / M / P | ASE C / M / P | Total AAE [95% animal-level interval]']
    for s in ('train', 'test', 'eval'):
        a, e, tot = PUB6[s]
        lines.append(f'{"XGB-UNetFuse (published, trained)":42s} {s:5s} {"":>4s} | ' + ' / '.join(f'{x:6.2f}' for x in a) + ' | ' + ' / '.join(f'{x:+6.2f}' for x in e) + f' | {tot:.2f}')
        for r in T6[T6.set == s].itertuples():
            lines.append(f'{r.method:42s} {s:5s} {r.frames:4d} | {r.AAE_Central:6.2f} / {r.AAE_Middle:6.2f} / {r.AAE_Peripheral:6.2f} | '
                         f'{r.ASE_Central:+6.2f} / {r.ASE_Middle:+6.2f} / {r.ASE_Peripheral:+6.2f} | {r.AAE_total:.2f} [{r.AAE_total_lo:.2f}, {r.AAE_total_hi:.2f}]')
        lines.append('')
    lines += ['=== TABLE 7 (centroid detection, tolerance 40 px, one-to-one; per-image means; optimal assignment, greedy and pooled in the csv) ===',
              f'{"method":42s} {"set":5s} {"scope":10s} {"J":>7s} {"P":>7s} {"R":>7s} {"F1":>7s}   (greedy J / pooled J)']
    for s in ('train', 'test'):
        for k, scope in enumerate(('Central', 'Middle', 'Peripheral', 'Overall')):
            j, p, r_, f1 = PUB7[s][k]
            lines.append(f'{"XGB-UNetFuse (published, trained)":42s} {s:5s} {scope:10s} {j:7.4f} {p:7.4f} {r_:7.4f} {f1:7.4f}')
        for o, v in PUB7_OTHERS.items():
            lines.append(f'{o + " (published, trained)":42s} {s:5s} {"Overall":10s} {v[s][0]:7.4f} {v[s][1]:7.4f} {v[s][2]:7.4f} {v[s][3]:7.4f}')
        for r in T7[T7.set == s].itertuples():
            extra = f'   ({r.greedy_J:.4f} / {r.pooled_J:.4f})' + (f'   J [{r.J_lo:.4f}, {r.J_hi:.4f}]' if r.scope == 'Overall' else '')
            lines.append(f'{r.method:42s} {s:5s} {r.scope:10s} {r.J:7.4f} {r.P:7.4f} {r.R:7.4f} {r.F1:7.4f}{extra}')
        lines.append('')
    (OUT / 'comparison.txt').write_text('\n'.join(lines))
    write_latex(T6, T7)
    print('\n'.join(lines))


def write_latex(T6, T7):
    def best(df, col, name_order):
        return df
    out = [r'% generated by external_xgb_protocol.py', r'\begin{table*}[t]', r'\caption{External data set, protocol of the XGB-UNetFuse paper \cite{gharaei2027bspc}, Table~6 (count error in \% of the manual count, mean over images; ASE positive = under-estimation). The published rows are trained on the train frames of this data set; our rows are frozen on RGC-Structured-2 and never saw these data.}',
           r'\label{tab:xgbcount}', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrcccccccc}', r'\hline',
           r'Method & Set & n & \multicolumn{3}{c}{AAE C / M / P} & \multicolumn{3}{c}{ASE C / M / P} & Total AAE \\', r'\hline']
    for s in ('train', 'test', 'eval'):
        a, e, tot = PUB6[s]
        out.append(f'XGB-UNetFuse (trained) & {s} & {"" } & ' + ' & '.join(f'{x:.2f}' for x in a) + ' & ' + ' & '.join(f'{x:+.2f}' for x in e) + f' & {tot:.2f} \\\\')
        for r in T6[T6.set == s].itertuples():
            nm = {'old': 'Ours, OLD', 'tier1': 'Ours, TIER1', 'centre': 'Centre-heat-map baseline', 'cp_zeroshot': 'Cellpose-SAM zero-shot', 'cp_finetuned': 'Cellpose-SAM fine-tuned'}[r.method]
            out.append(f'{nm} & {s} & {r.frames} & {r.AAE_Central:.2f} & {r.AAE_Middle:.2f} & {r.AAE_Peripheral:.2f} & {r.ASE_Central:+.2f} & {r.ASE_Middle:+.2f} & {r.ASE_Peripheral:+.2f} & {r.AAE_total:.2f} \\\\')
        out.append(r'\hline')
    out += [r'\end{tabular}', r'\end{table*}', '', r'\begin{table*}[t]',
            r'\caption{External data set, protocol of the XGB-UNetFuse paper, Table~7: centroid detection with a matching tolerance of 40 pixels, no border exclusion; J, P, R, F1 are means over images. The published rows are trained on the train frames, our rows are not.}',
            r'\label{tab:xgbdet}', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llcccccccccccc}', r'\hline',
            r'Method & Set & \multicolumn{4}{c}{Central} & \multicolumn{4}{c}{Middle} & \multicolumn{4}{c}{Peripheral} \\',
            r' & & J & P & R & F1 & J & P & R & F1 & J & P & R & F1 \\', r'\hline']
    for s in ('train', 'test'):
        out.append('XGB-UNetFuse (trained) & ' + s + ' & ' + ' & '.join(f'{x:.4f}' for k in range(3) for x in PUB7[s][k]) + r' \\')
        for m in [m for m in LABELS if m in set(T7.method)]:
            rr = {r.scope: r for r in T7[(T7.method == m) & (T7.set == s)].itertuples()}
            nm = {'old': 'Ours, OLD', 'tier1': 'Ours, TIER1', 'centre': 'Centre-heat-map baseline', 'cp_zeroshot': 'Cellpose-SAM zero-shot', 'cp_finetuned': 'Cellpose-SAM fine-tuned'}[m]
            out.append(f'{nm} & {s} & ' + ' & '.join(f'{getattr(rr[sc], k):.4f}' for sc in ('Central', 'Middle', 'Peripheral') for k in ('J', 'P', 'R', 'F1')) + r' \\')
        out.append(r'\hline')
    out += [r'\end{tabular}', r'\end{table*}', '', '% Overall columns (all regions):']
    for s in ('train', 'test'):
        j, p, r_, f1 = PUB7[s][3]
        out.append(f'% published {s}: J {j} P {p} R {r_} F1 {f1}')
        for m in [m for m in LABELS if m in set(T7.method)]:
            q = T7[(T7.method == m) & (T7.set == s) & (T7.scope == 'Overall')].iloc[0]
            out.append(f'% {m} {s}: J {q.J:.4f} P {q.P:.4f} R {q.R:.4f} F1 {q.F1:.4f}')
    (OUT / 'tables.tex').write_text('\n'.join(out))


if __name__ == '__main__':
    import external_dataset_eval as _X
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'score'])
    ap.add_argument('--methods', nargs='+', default=['old', 'tier1'], choices=list(LABELS))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--root', default=str(_X.DEFAULT_ROOT))
    ap.add_argument('--animal_key', default='numeric', choices=['numeric', 'full'])
    a = ap.parse_args()
    if a.mode == 'run':
        run(a.methods, a.limit, a.root, a.animal_key)
    else:
        tables(score(a.root, a.animal_key))
