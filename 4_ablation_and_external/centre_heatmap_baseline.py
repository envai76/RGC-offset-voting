"""Baseline: the usual centre-heat-map detector (CenterNet / dense-centre style) trained on the SAME dots.

Same network, same data, same windows, same optimiser, same 15 epochs and same stage-1 start as every other variant of this folder; only the loss
differs (variant `centroid_only` in variants.py: only the Gaussian centre heat map is trained, no mask, no offset, no scale). Cells are the local
maxima of the predicted heat map. Decoder settings (heat-map threshold, minimum distance between peaks) are tuned on the same four tuning animals
by F2 (as for our decoder), then frozen and applied once to the 264 test frames, with the same four-flip averaging and the same ruler.

Run order (from the folder 4_ablation_and_external, nothing else on the GPU):
    1.  python train_variant.py --variant centroid_only --epochs 15 --workers 0      # about 2.7 h; resumes by itself if you start it again after a crash
    2.  python centre_heatmap_baseline.py tune                                        # about 10 to 15 minutes (96 tuning frames)
    3.  python centre_heatmap_baseline.py test                                        # about 10 minutes (264 test frames)
Outputs: artifacts/centre_heatmap_baseline/ (tuning_grid.csv, tuned.json, test_per_image.csv, test_pooled.csv, summary.txt)
Every step can be repeated; `test` needs `tuned.json` from `tune`.

Caveat for the paper: the backbone starts from the stage-1 checkpoint, which was trained with all heads, so this baseline is a centre-heat-map
head fine-tuned on features that already saw offsets. It is a strong version of the baseline, not a from-scratch one.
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
OUT = HERE / 'artifacts' / 'centre_heatmap_baseline'
CHECKPOINT = HERE / 'artifacts' / 'training' / 'centroid_only' / 'latest.pth'
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]   # widened after the first run: only 0.4 and 0.5 worked (0.3 floods, 0.6 finds nothing)
PEAK_DISTANCES = [5, 7, 9, 11, 13, 15]
MAX_PEAKS = 2000


@torch.inference_mode()
def heat_once(image_u8, net, device, batch_size=2):
    """Centre heat map (probability) of one image, by tiles, same tiling as rgc_decode.predict_full_image."""
    h, w = image_u8.shape
    core_h = max(VALID_SIZE, int(np.ceil(h / VALID_SIZE)) * VALID_SIZE)
    core_w = max(VALID_SIZE, int(np.ceil(w / VALID_SIZE)) * VALID_SIZE)
    pad_bottom, pad_right = core_h - h + HALO, core_w - w + HALO
    padded = cv2.copyMakeBorder(robust_normalize(image_u8), HALO, pad_bottom, HALO, pad_right, cv2.BORDER_REFLECT_101)
    logits = np.zeros((core_h, core_w), np.float32)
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
            logits[y:y + VALID_SIZE, x:x + VALID_SIZE] += out[b, 0, sl, sl]
            weight[y:y + VALID_SIZE, x:x + VALID_SIZE] += 1
    logits /= weight
    return (1 / (1 + np.exp(-np.clip(logits, -30, 30))))[:h, :w]


def heat_map(image_u8, net, device, tta=True):
    modes = RD.TTA_MODES if tta else ('none',)
    maps = [RD.flip_image(heat_once(RD.flip_image(image_u8, m), net, device), m) for m in modes]     # a flip is its own inverse
    return np.mean(maps, axis=0).astype(np.float32)


def decode_heat(heat, threshold, peak_distance):
    found = peak_local_max(heat, min_distance=int(peak_distance), threshold_abs=float(threshold), exclude_border=False, num_peaks=MAX_PEAKS)
    return np.asarray([(float(c), float(r)) for r, c in found], np.float32).reshape(-1, 2)


def load_net(device):
    assert CHECKPOINT.exists(), f'train first: python train_variant.py --variant centroid_only --epochs 15 --workers 0 ({CHECKPOINT} is missing)'
    assert (CHECKPOINT.parent / 'done.json').exists(), 'training of centroid_only has not finished (no done.json)'
    net, payload = M.load_checkpoint_model(CHECKPOINT, device)
    assert payload['epoch'] == payload['epochs'], 'checkpoint is not from the last epoch'
    return net


def tune():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_net(device)
    rows = []
    for row in tqdm(list(E.tuning_manifest().itertuples(index=False)), desc='tune centre heat map'):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        heat = heat_map(image, net, device)
        for t in THRESHOLDS:
            for d in PEAK_DISTANCES:
                points = decode_heat(heat, t, d)
                m = bc.match_refined(gt, points, image.shape)
                rows.append({'threshold': t, 'peak_distance': d, 'animal_id': row.animal_id,
                             'TP_total': len(m['strict_matches']) + len(m['rescue_matches']), 'FN_missed': len(m['unmatched_gt']),
                             'FP_interior': len(m['interior_unmatched_pred']), 'FP_border_ignored': len(m['border_unmatched_pred']),
                             'predicted_count': len(points), 'gt_count': len(gt)})
    frame = pd.DataFrame(rows)
    grid = pd.DataFrame([{'threshold': k[0], 'peak_distance': k[1], **bc.pooled(g)} for k, g in frame.groupby(['threshold', 'peak_distance'])])
    grid = grid.sort_values('F2', ascending=False).reset_index(drop=True)
    grid.to_csv(OUT / 'tuning_grid.csv', index=False)
    best = grid.iloc[0]
    edge = [name for name, value, values in (('threshold', best.threshold, THRESHOLDS), ('peak_distance', best.peak_distance, PEAK_DISTANCES))
            if value in (min(values), max(values))]
    tuned = {'threshold': float(best.threshold), 'peak_distance': int(best.peak_distance), 'tuning_F2': float(best.F2), 'tuning_F1': float(best.F1),
             'tuning_missed': int(best.FN), 'tuning_extra_interior': int(best.FP_interior), 'edge_of_grid': edge}
    (OUT / 'tuned.json').write_text(json.dumps(tuned, indent=2))
    print(grid.head(10).round(2).to_string(index=False))
    print('chosen:', tuned)
    if edge:
        print('!! the best setting is at the edge of the grid for', edge, '- widen THRESHOLDS / PEAK_DISTANCES in this file and run tune again')


def test():
    OUT.mkdir(parents=True, exist_ok=True)
    tuned = json.loads((OUT / 'tuned.json').read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_net(device)
    rows = []
    for row in tqdm(list(E.test_manifest().itertuples(index=False)), desc='test centre heat map'):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        points = decode_heat(heat_map(image, net, device), tuned['threshold'], tuned['peak_distance'])
        rows.append(bc.score_row('centre_heatmap', row, gt, points, image.shape))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'test_per_image.csv', index=False)
    pooled = E.pooled_table({'centre_heatmap': df})
    pooled['missed'] = int(df.FN_missed.sum())
    pooled['extra_interior'] = int(df.FP_interior.sum())
    pooled.to_csv(OUT / 'test_pooled.csv', index=False)
    text = ['Centre-heat-map baseline, test = RGC-Structured-2 (cells)', pooled[['method', 'missed', 'extra_interior', 'recall', 'precision', 'F1', 'F2']].round(2).to_string(index=False),
            '', 'tuned on the tuning animals: ' + json.dumps(tuned), '',
            'For comparison (same ruler): TIER1 1,128 missed / 4,057 extra, F2 97.98; OLD 3,010 / 2,825, F2 96.47.']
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
