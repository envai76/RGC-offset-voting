"""Baseline: density regression trained on the SAME dots (the classic counting formulation).

The network (same backbone, data, windows, optimiser, 15 epochs and stage-1 start as every other variant) predicts a density map: every dot becomes a
Gaussian (sigma 3 px) that sums to 1, multiplied by 100, trained with the mean squared error (variant `density_only`; the output of the centroid head
is used as the density map). The count of a frame is the integral of the prediction divided by 100. Density maps do not place cells, so the
baseline is scored in two ways:
  (a) count agreement: predicted count of every frame against the annotated count (net error in cells, pooled bias, Bland-Altman of the relative
      difference per frame, animal-level 95% interval of the pooled bias). No cell-level matching is possible from the integral alone.
  (b) cell level: local maxima of the density map are taken as cells and scored with the same ruler as every other method (peak threshold and minimum
      distance tuned on the four tuning animals by F2, then frozen). This is the usual way to read positions from a density map.

Run order (from the folder 4_ablation_and_external, nothing else on the GPU):
    1.  python train_variant.py --variant density_only --epochs 15 --workers 0      # about 2.7 h; start it again to resume after a crash
    2.  python density_baseline.py tune                                               # about 10 to 15 minutes (96 tuning frames)
    3.  python density_baseline.py test                                               # about 10 minutes (264 test frames)
Outputs: artifacts/density_baseline/ (tuning_grid.csv, tuned.json, test_per_image.csv, test_pooled.csv, count_agreement.csv, summary.txt)

Caveat for the paper: the backbone starts from the stage-1 checkpoint (trained with all heads), so this is a strong version of the baseline.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.feature import peak_local_max
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_data as D          # noqa: E402
import rgc_model as M         # noqa: E402
import rgc_decode as RD       # noqa: E402
import rgc_eval as E          # noqa: E402
from rgc_data import HALO, INPUT_SIZE, VALID_SIZE, robust_normalize   # noqa: E402

bc = E.bc
OUT = HERE / 'artifacts' / 'density_baseline'
CHECKPOINT = HERE / 'artifacts' / 'training' / 'density_only' / 'latest.pth'
DENSITY_SCALE = 100.0                                           # must equal density_scale of the loss
SIGMA = 3.0
SINGLE_PEAK = DENSITY_SCALE / (2 * np.pi * SIGMA ** 2)         # height of the density of one isolated cell (about 1.77)
THRESHOLD_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]   # peak threshold as a fraction of SINGLE_PEAK
PEAK_DISTANCES = [3, 5, 7, 9]
MAX_PEAKS = 2000


@torch.inference_mode()
def density_once(image_u8, net, device, batch_size=2):
    h, w = image_u8.shape
    core_h = max(VALID_SIZE, int(np.ceil(h / VALID_SIZE)) * VALID_SIZE)
    core_w = max(VALID_SIZE, int(np.ceil(w / VALID_SIZE)) * VALID_SIZE)
    pad_bottom, pad_right = core_h - h + HALO, core_w - w + HALO
    padded = cv2.copyMakeBorder(robust_normalize(image_u8), HALO, pad_bottom, HALO, pad_right, cv2.BORDER_REFLECT_101)
    acc = np.zeros((core_h, core_w), np.float32)
    weight = np.zeros((core_h, core_w), np.float32)
    jobs = [(y, x) for y in RD.positions(core_h, VALID_SIZE) for x in RD.positions(core_w, VALID_SIZE)]
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        tensor = torch.from_numpy(np.stack([padded[y:y + INPUT_SIZE, x:x + INPUT_SIZE][None] for y, x in chunk]).astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            out = net(tensor)['centroid']
        out = out.float().cpu().numpy()
        for b, (y, x) in enumerate(chunk):
            sl = slice(HALO, HALO + VALID_SIZE)
            acc[y:y + VALID_SIZE, x:x + VALID_SIZE] += out[b, 0, sl, sl]
            weight[y:y + VALID_SIZE, x:x + VALID_SIZE] += 1
    return (acc / weight)[:h, :w]


def density_map(image_u8, net, device, tta=True):
    modes = RD.TTA_MODES if tta else ('none',)
    maps = [RD.flip_image(density_once(RD.flip_image(image_u8, m), net, device), m) for m in modes]
    return np.maximum(np.mean(maps, axis=0), 0).astype(np.float32)


def decode_density(density, fraction, peak_distance):
    found = peak_local_max(density, min_distance=int(peak_distance), threshold_abs=float(fraction * SINGLE_PEAK), exclude_border=False, num_peaks=MAX_PEAKS)
    return np.asarray([(float(c), float(r)) for r, c in found], np.float32).reshape(-1, 2)


def load_net(device):
    assert CHECKPOINT.exists(), f'train first: python train_variant.py --variant density_only --epochs 15 --workers 0 ({CHECKPOINT} is missing)'
    assert (CHECKPOINT.parent / 'done.json').exists(), 'training of density_only has not finished (no done.json)'
    net, payload = M.load_checkpoint_model(CHECKPOINT, device)
    assert payload['epoch'] == payload['epochs'], 'checkpoint is not from the last epoch'
    return net


def tune():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_net(device)
    rows = []
    for row in tqdm(list(E.tuning_manifest().itertuples(index=False)), desc='tune density peaks'):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        dens = density_map(image, net, device)
        for f in THRESHOLD_FRACTIONS:
            for d in PEAK_DISTANCES:
                points = decode_density(dens, f, d)
                m = bc.match_refined(gt, points, image.shape)
                rows.append({'threshold_fraction': f, 'peak_distance': d, 'animal_id': row.animal_id,
                             'TP_total': len(m['strict_matches']) + len(m['rescue_matches']), 'FN_missed': len(m['unmatched_gt']),
                             'FP_interior': len(m['interior_unmatched_pred']), 'FP_border_ignored': len(m['border_unmatched_pred']),
                             'predicted_count': len(points), 'gt_count': len(gt)})
    frame = pd.DataFrame(rows)
    grid = pd.DataFrame([{'threshold_fraction': k[0], 'peak_distance': k[1], **bc.pooled(g)} for k, g in frame.groupby(['threshold_fraction', 'peak_distance'])])
    grid = grid.sort_values('F2', ascending=False).reset_index(drop=True)
    grid.to_csv(OUT / 'tuning_grid.csv', index=False)
    best = grid.iloc[0]
    edge = [n for n, v, vs in (('threshold_fraction', best.threshold_fraction, THRESHOLD_FRACTIONS), ('peak_distance', best.peak_distance, PEAK_DISTANCES))
            if v in (min(vs), max(vs))]
    tuned = {'threshold_fraction': float(best.threshold_fraction), 'peak_distance': int(best.peak_distance), 'tuning_F2': float(best.F2),
             'tuning_F1': float(best.F1), 'tuning_missed': int(best.FN), 'tuning_extra_interior': int(best.FP_interior), 'edge_of_grid': edge}
    (OUT / 'tuned.json').write_text(json.dumps(tuned, indent=2))
    print(grid.head(10).round(2).to_string(index=False))
    print('chosen:', tuned)
    if edge:
        print('!! the best setting is at the edge of the grid for', edge, '- widen THRESHOLD_FRACTIONS / PEAK_DISTANCES in this file and run tune again')


def bootstrap_bias(frame, n_boot=5000, seed=0):
    """Pooled bias (%) of the predicted count with an animal-level 95% interval."""
    animals = sorted(frame.animal_id.astype(str).unique())
    sums = frame.assign(animal_id=frame.animal_id.astype(str)).groupby('animal_id')[['pred_count', 'gt_count']].sum().loc[animals].to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    boot = [100 * (s[:, 0].sum() - s[:, 1].sum()) / s[:, 1].sum() for s in sums[draws]]
    point = 100 * (sums[:, 0].sum() - sums[:, 1].sum()) / sums[:, 1].sum()
    return float(point), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def test():
    OUT.mkdir(parents=True, exist_ok=True)
    tuned = json.loads((OUT / 'tuned.json').read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_net(device)
    rows, counts = [], []
    for row in tqdm(list(E.test_manifest().itertuples(index=False)), desc='test density'):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        dens = density_map(image, net, device)
        counts.append({'image_id': row.image_id, 'animal_id': row.animal_id, 'region': row.region,
                       'pred_count': float(dens.sum() / DENSITY_SCALE), 'gt_count': len(gt)})
        points = decode_density(dens, tuned['threshold_fraction'], tuned['peak_distance'])
        rows.append(bc.score_row('density_peaks', row, gt, points, image.shape))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'test_per_image.csv', index=False)
    pooled = E.pooled_table({'density_peaks': df})
    pooled['missed'] = int(df.FN_missed.sum())
    pooled['extra_interior'] = int(df.FP_interior.sum())
    pooled.to_csv(OUT / 'test_pooled.csv', index=False)

    c = pd.DataFrame(counts)
    c['relative_difference_pct'] = 100 * (c.pred_count - c.gt_count) / c.gt_count
    c.to_csv(OUT / 'count_agreement.csv', index=False)
    net_error = float(c.pred_count.sum() - c.gt_count.sum())
    bias, lo, hi = bootstrap_bias(c)
    ba_mean, ba_sd = float(c.relative_difference_pct.mean()), float(c.relative_difference_pct.std())
    mae = float((c.pred_count - c.gt_count).abs().mean())
    text = ['Density-regression baseline, test = RGC-Structured-2',
            '', '(a) count agreement (integral of the density map, whole frame, against all annotated dots)',
            f'  net count error: {net_error:+.0f} cells of {int(c.gt_count.sum())}; pooled bias {bias:+.2f}% [{lo:+.2f}, {hi:+.2f}] (animal-level 95%)',
            f'  per frame: mean absolute error {mae:.1f} cells; Bland-Altman bias {ba_mean:+.2f}% , limits {ba_mean - 1.96 * ba_sd:+.2f}% to {ba_mean + 1.96 * ba_sd:+.2f}%',
            '', '(b) cell level, peaks of the density map (same ruler as every other method)',
            pooled[['method', 'missed', 'extra_interior', 'recall', 'precision', 'F1', 'F2']].round(2).to_string(index=False),
            '', 'tuned on the tuning animals: ' + json.dumps(tuned), '',
            'For comparison: TIER1 1,128 missed / 4,057 extra, F2 97.98; OLD 3,010 / 2,825, F2 96.47 (OLD net error -185 cells).']
    (OUT / 'summary.txt').write_text('\n'.join(text))
    print('\n'.join(text))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'tune':
        tune()
    elif mode == 'test':
        test()
    else:
        print(__doc__)
