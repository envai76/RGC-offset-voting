"""Metrics on the external XGB_UNetFuse images: count accuracy, recall, precision, F1, F2 and more. No images are saved.

Runs our frozen network (method 08) with the decoders OLD and TIER1 (no re-tuning) on all 923 frames, then prints and saves:
  CELL LEVEL (the 893 frames that have dots; same ruler as the paper: strict 25 px, rescue 45 px, border 35 px, interior-only precision)
      TP, missed (FN), additional interior detections (FP), border detections ignored, recall, precision, F1, F2   with animal-level 95% intervals
  COUNT LEVEL, against the MANUAL count (all 923 frames) and against the annotated dots (893 frames)
      net error (cells), pooled bias %, mean absolute error, MAPE, RMSE, mean per-frame accuracy (1 - |error| / reference), Pearson r, R^2,
      ICC(2,1), Bland-Altman bias and 95% limits of the relative difference; intervals for the pooled bias, MAE, MAPE and r are animal-level.

Run (from the folder 4_ablation_and_external, environment torch_env, nothing else on the GPU; about 30 to 40 minutes; resumable):
    python external_metrics.py
    python external_metrics.py --decoders tier1          # only TIER1 (faster)
    python external_metrics.py --limit 40                # first 40 frames only (quick test)
    python external_metrics.py --summary_only            # recompute the tables from the saved per-frame file (seconds)
Outputs in artifacts/external_xgb_metrics/: frames.csv (one row per frame and decoder), metrics.csv, summary.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_decode as RD                       # noqa: E402
import rgc_model as M                         # noqa: E402
import external_dataset_eval as X             # noqa: E402  (manifest, red-channel reader, frozen decoders, network path)

bc = X.bc
OUT = HERE / 'artifacts' / 'external_xgb_metrics'
N_BOOT = 5000


# ------------------------------------------------------------------ run the network
def run(manifest, decoders, limit):
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / 'frames.csv'
    frames = pd.read_csv(csv, dtype={'animal_id': str}) if csv.exists() else pd.DataFrame()
    done = set(frames.image_id) if len(frames) else set()
    todo = [r for r in manifest.itertuples(index=False) if r.image_id not in done]
    if limit:
        todo = todo[:limit]
    print(len(done), 'frames already done,', len(todo), 'to do')
    if not todo:
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = M.load_checkpoint_model(X.CKPT08, device)[0]
    cfgs = {k: v for k, v in X.configs().items() if k in decoders}
    need_tta = any(c.tta for c in cfgs.values())
    new = []
    for n, r in enumerate(tqdm(todo, desc='external frames'), 1):
        gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
        image = X.read_red(r.raw_path, gt)
        single, averaged = RD.predict_maps(image, net, device, tta=need_tta)
        for name, cfg in cfgs.items():
            pts = RD.decode(averaged if cfg.tta else single, cfg)
            row = {'decoder': name, 'image_id': r.image_id, 'animal_id': r.animal_id, 'split': r.split, 'region': r.region,
                   'manual_count': r.manual_count, 'dot_count': len(gt) if gt is not None else np.nan, 'detections_all': len(pts)}
            if gt is not None:
                m = bc.match_refined(gt, pts, image.shape)
                row.update({'TP': len(m['strict_matches']) + len(m['rescue_matches']), 'FN': len(m['unmatched_gt']),
                            'FP_interior': len(m['interior_unmatched_pred']), 'FP_border_ignored': len(m['border_unmatched_pred'])})
            new.append(row)
        if n % 50 == 0 or n == len(todo):
            frames = pd.concat([frames, pd.DataFrame(new)], ignore_index=True)
            frames.to_csv(csv, index=False)
            new = []


# ------------------------------------------------------------------ metrics
def cell_metrics(counts):
    """counts: array [TP, FN, FP_interior] summed -> recall, precision, F1, F2 (percent)."""
    tp, fn, fp = counts
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f = lambda b: (1 + b * b) * p * r / max(b * b * p + r, 1e-12)
    return {'recall': 100 * r, 'precision': 100 * p, 'F1': 100 * f(1), 'F2': 100 * f(2)}


def icc21(x, y):
    d = np.column_stack([x, y]).astype(float)
    n, k = d.shape
    grand = d.mean()
    msr = k * ((d.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = (((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + grand) ** 2).sum()) / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def count_metrics(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    err = pred - ref
    rel = 100 * err / ref
    r = float(np.corrcoef(pred, ref)[0, 1]) if len(pred) > 2 and pred.std() > 0 else np.nan
    return {'net_error_cells': float(err.sum()), 'pooled_bias_pct': float(100 * err.sum() / ref.sum()), 'MAE_cells': float(np.abs(err).mean()),
            'MAPE_pct': float(np.abs(rel).mean()), 'RMSE_cells': float(np.sqrt((err ** 2).mean())), 'accuracy_pct': float(100 - np.abs(rel).mean()),
            'pearson_r': r, 'R2': r ** 2 if r == r else np.nan, 'ICC21': icc21(pred, ref) if len(pred) > 2 else np.nan,
            'BA_bias_pct': float(rel.mean()), 'BA_lower_pct': float(rel.mean() - 1.96 * rel.std(ddof=1)), 'BA_upper_pct': float(rel.mean() + 1.96 * rel.std(ddof=1))}


def animal_bootstrap(frame, metric_fn, n_boot=N_BOOT, seed=0):
    """Point value and animal-level 95% interval of metric_fn(frame subset); the same animals are resampled for every call with the same seed."""
    groups = [g.index.to_numpy() for _, g in frame.groupby('animal_id')]
    draws = np.random.default_rng(seed).integers(0, len(groups), (n_boot, len(groups)))
    values = [metric_fn(frame.loc[np.concatenate([groups[i] for i in d])]) for d in draws]
    values = np.asarray(values, float)
    return metric_fn(frame), np.nanpercentile(values, 2.5, axis=0), np.nanpercentile(values, 97.5, axis=0)


def summarise():
    parts = [pd.read_csv(p, dtype={'animal_id': str}) for p in (OUT / 'frames.csv', OUT / 'frames_cellpose.csv') if p.exists()]
    frames = pd.concat(parts, ignore_index=True)
    rows, lines = [], ['External test, XGB_UNetFuse data, frozen settings, no re-tuning (cells; animal-level 95% intervals in brackets)',
                       'old / tier1 = our network with the two decoders; cp_zeroshot / cp_finetuned = Cellpose-SAM (F2-tuned settings)']
    for name in [d for d in ('old', 'tier1', 'cp_zeroshot', 'cp_finetuned') if d in set(frames.decoder)]:
        f = frames[frames.decoder == name].reset_index(drop=True)
        lines += ['', f'==== decoder {name.upper()} ====']
        # ---- cell level
        c = f.dropna(subset=['dot_count']).reset_index(drop=True)
        total = lambda d: np.array([d.TP.sum(), d.FN.sum(), d.FP_interior.sum()], float)
        keys = ['recall', 'precision', 'F1', 'F2']
        point, lo, hi = animal_bootstrap(c, lambda d: np.array([cell_metrics(total(d))[k] for k in keys]))
        sums = total(c)
        lines.append(f'CELL LEVEL, {len(c)} frames with dots, {int(c.dot_count.sum())} annotated cells, {c.animal_id.nunique()} animals')
        lines.append(f'  matched {int(sums[0])}, missed {int(sums[1])}, additional interior detections {int(sums[2])}, border detections ignored {int(c.FP_border_ignored.sum())}')
        for i, k in enumerate(keys):
            lines.append(f'  {k:9s} {point[i]:6.2f}  [{lo[i]:.2f}, {hi[i]:.2f}]')
            rows.append({'decoder': name, 'level': 'cell', 'reference': 'dots', 'metric': k, 'value': point[i], 'lo': lo[i], 'hi': hi[i], 'frames': len(c)})
        for k, v in (('TP', sums[0]), ('missed', sums[1]), ('additional_interior', sums[2])):
            rows.append({'decoder': name, 'level': 'cell', 'reference': 'dots', 'metric': k, 'value': v, 'lo': np.nan, 'hi': np.nan, 'frames': len(c)})
        # ---- count level: manual count and annotated dots as reference; the predicted count is (a) all detections of a frame or (b) interior detections,
        #      which is what the ruler counts (TP + interior additional) and what the in-domain agreement table of the paper uses
        c = c.assign(detections_interior=c.TP + c.FP_interior)
        for ref_name, col, sub in (('manual count', 'manual_count', f.dropna(subset=['manual_count'])), ('annotated dots', 'dot_count', c)):
            for pred_name, pred_col in (('all detections', 'detections_all'), ('interior detections', 'detections_interior')):
                sub2 = sub.copy()
                if pred_col == 'detections_interior':
                    sub2 = c.dropna(subset=[col]) if col == 'manual_count' else c
                    sub2 = sub2.assign(detections_interior=sub2.TP + sub2.FP_interior)
                sub2 = sub2.reset_index(drop=True)
                keys2 = ['pooled_bias_pct', 'MAE_cells', 'MAPE_pct', 'pearson_r']
                point2, lo2, hi2 = animal_bootstrap(sub2, lambda d: np.array([count_metrics(d[pred_col], d[col])[k] for k in keys2]))
                full = count_metrics(sub2[pred_col], sub2[col])
                label = f'{ref_name}, {pred_name}'
                lines.append(f'COUNT LEVEL against the {ref_name}, predicted count = {pred_name}: {len(sub2)} frames, {int(sub2[col].sum())} cells')
                for k, v in full.items():
                    ci = f'  [{lo2[keys2.index(k)]:.2f}, {hi2[keys2.index(k)]:.2f}]' if k in keys2 else ''
                    lines.append(f'  {k:17s} {v:9.2f}{ci}')
                    rows.append({'decoder': name, 'level': 'count', 'reference': label, 'metric': k, 'value': v,
                                 'lo': lo2[keys2.index(k)] if k in keys2 else np.nan, 'hi': hi2[keys2.index(k)] if k in keys2 else np.nan, 'frames': len(sub2)})
    d = frames[(frames.decoder == frames.decoder.iloc[0]) & frames.dot_count.notna()]
    lines += ['', f'Annotated dots against the manual count ({len(d)} frames): net {int(d.dot_count.sum() - d.manual_count.sum()):+d} cells, '
                  f'{int((d.dot_count != d.manual_count).sum())} frames differ, largest difference {int((d.dot_count - d.manual_count).abs().max())} cells']
    pd.DataFrame(rows).to_csv(OUT / 'metrics.csv', index=False)
    (OUT / 'summary.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(X.DEFAULT_ROOT))
    ap.add_argument('--animal_key', default='numeric', choices=['numeric', 'full'])
    ap.add_argument('--decoders', nargs='+', default=['old', 'tier1'], choices=['old', 'tier1'])
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--summary_only', action='store_true')
    a = ap.parse_args()
    if not a.summary_only:
        run(X.build_manifest(Path(a.root), a.animal_key), a.decoders, a.limit)
    summarise()
