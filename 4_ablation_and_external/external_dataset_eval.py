"""External test: our frozen network and decoders on the older, independently collected RBPMS data set (XGB_UNetFuse), with NO re-tuning.

Data: XGB_UNetFuse/Dataset (set RGC_EXTERNAL_ROOT to change)  (923 frames, 1400 x 1400, 49 animal groups; the TIFF files carry the signal in the RED channel)
  train/ test/   : frames with one dot per cell (gt/*.png)  -> 893 frames: cell-level evaluation with the SAME ruler as the paper
  eval/          : 30 frames without dots, but with manual counts -> count agreement only
  manaull_counts.csv : manual count of every one of the 923 frames
Nothing of this data was used to train or tune our network, so all frames are an external test. The old train/test split of that data set is ignored.

Method: method 08 network (EMA, epoch 40), decoders OLD and TIER1 exactly as frozen on RGC-Structured-2 (same thresholds, same radius rule).
Ruler: strict 25 px, rescue 45 px, border 35 px, interior-only precision, animal-level bootstrap (5,000 resamples, seed 0) -- unchanged.

Run (from the folder 4_ablation_and_external, kernel/environment torch_env, nothing else on the GPU):
    python external_dataset_eval.py check      # 6 frames, about 1 minute: prints scores and saves overlays to artifacts/external_xgb/check/ - LOOK AT THEM FIRST
    python external_dataset_eval.py run        # all 923 frames, about 30 to 40 minutes; resumable (start again after a crash)
Outputs in artifacts/external_xgb/: per_image_cells.csv, counts.csv, pooled_cells.csv, differences_tier1_minus_old.csv, by_region.csv, summary.txt
Optional arguments: --root PATH  (data folder), --animal_key numeric|full  (numeric: '23' and '23_8' count as one animal for the bootstrap = wider, safer intervals)
"""
import argparse
import os
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_data as D          # noqa: E402
import rgc_model as M         # noqa: E402
import rgc_decode as RD       # noqa: E402
import rgc_eval as E          # noqa: E402

bc = E.bc
DEFAULT_ROOT = Path(os.environ.get('RGC_EXTERNAL_ROOT', str(D.ROOT / 'XGB_UNetFuse' / 'Dataset')))   # clone of github.com/envai76/XGB_UNetFuse
OUT = HERE / 'artifacts' / 'external_xgb'
NAME = re.compile(r'^(\d+(?:_\d+)?)_?([lr])([a-z])(\d)\.png$')      # e.g. 10ld2.png, 23_8_lr2.png : animal group, eye, quadrant letter, frame
CKPT08 = D.V2_ARTIFACTS / 'training' / '08_geometry_consistent_finetune' / 'latest.pth'


def _orientation_tag(path):
    with Image.open(path) as im:                                         # header only, pixels are not decoded
        tags = getattr(im, 'tag_v2', None)
        return tags.get(274, 1) if tags is not None else 1


def best_rotation(red, gt):
    """Six frames (animal 6) carry an EXIF orientation tag, and their dots follow the displayed orientation, not the stored pixels.
    The rotation (multiples of 90 degrees) for which the dots sit on bright cells is chosen from the data."""
    smooth = cv2.GaussianBlur(red.astype(np.float32), (0, 0), 8)
    xs, ys = np.clip(np.rint(gt[:, 0]).astype(int), 0, red.shape[1] - 1), np.clip(np.rint(gt[:, 1]).astype(int), 0, red.shape[0] - 1)
    scores = [float(np.rot90(smooth, k)[ys, xs].mean() / smooth.mean()) for k in range(4)]
    return np.ascontiguousarray(np.rot90(red, int(np.argmax(scores))))


def read_red(path, gt=None):
    """Red channel (the signal) as uint8. cv2 is used because PIL fails on the frames with an orientation tag; the tag itself is ignored and,
    for tagged frames with dots, the rotation is chosen from the dots (best_rotation)."""
    a = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if a is None:
        raise FileNotFoundError(path)
    red = np.ascontiguousarray(a[..., 2])                                # OpenCV order is BGR: index 2 is red
    if _orientation_tag(path) not in (None, 1) and gt is not None and len(gt):
        red = best_rotation(red, gt)
    return red


def build_manifest(root, animal_key):
    manual = {}
    for line in (root / 'manaull_counts.csv').read_text().splitlines()[1:]:
        name, count = line.rsplit(',', 1)
        manual[name.strip()] = int(count)
    rows = []
    for split in ('train', 'test', 'eval'):
        for f in sorted(p.name for p in (root / split / 'orig').iterdir()):
            m = NAME.match(f)
            assert m, f'unexpected file name {f}'
            gt = root / split / 'gt' / f
            group = m.group(1)
            rows.append({'image_id': f[:-4], 'split': split, 'animal_id': group.split('_')[0] if animal_key == 'numeric' else group,
                         'animal_group': group, 'eye': m.group(2), 'region': m.group(3), 'frame': int(m.group(4)),
                         'raw_path': str(root / split / 'orig' / f), 'dots_path': str(gt) if gt.exists() else '', 'manual_count': manual.get(f[:-4], np.nan)})
    return pd.DataFrame(rows)


def configs():
    tier1 = RD.config_from_record(json.load(open(D.ROOT / '2_decoder' / 'artifacts' / 'tier1_recall_oriented_decoder' / 'frozen_decoder.json')))
    old_record = json.load(open(D.V2_ARTIFACTS / 'method08_selected_pair' / 'finetune_epoch_040' / 'frozen_decoder.json'))
    old = RD.config_from_record(old_record, local_threshold=False, per_peak_radius=False, tta=False)
    return {'old': old, 'tier1': tier1}


def overlay(image, gt, pred, path):
    rgb = cv2.cvtColor(cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    for x, y in gt:
        cv2.circle(rgb, (int(round(x)), int(round(y))), 4, (0, 255, 0), -1)          # annotated dots: green
    for x, y in pred:
        cv2.circle(rgb, (int(round(x)), int(round(y))), 9, (0, 0, 255), 2)            # TIER1 detections: red rings
    cv2.imwrite(str(path), rgb)


def check(manifest, net, device, cfgs):
    (OUT / 'check').mkdir(parents=True, exist_ok=True)
    with_dots = manifest[manifest.dots_path != ''].reset_index(drop=True)
    sample = with_dots.iloc[np.linspace(0, len(with_dots) - 1, 6).astype(int)]
    for r in sample.itertuples(index=False):
        gt = bc.extract_dot_points(r.dots_path)
        image = read_red(r.raw_path, gt)
        single, averaged = RD.predict_maps(image, net, device, tta=True)
        line = [f'{r.image_id:12s} dots {len(gt):4d} manual {r.manual_count:4.0f}']
        for name, cfg in cfgs.items():
            pts = RD.decode(averaged if cfg.tta else single, cfg)
            m = bc.match_refined(gt, pts, image.shape)
            line.append(f'{name}: pred {len(pts):4d} missed {len(m["unmatched_gt"]):3d} extra {len(m["interior_unmatched_pred"]):3d}')
            if name == 'tier1':
                overlay(image, gt, pts, OUT / 'check' / f'{r.image_id}_tier1.png')
        print(' | '.join(line))
    print('overlays (green = annotated dots, red rings = TIER1 detections) in', OUT / 'check', '- open a few and judge whether the dots sit on the cells')


def run(manifest, net, device, cfgs):
    OUT.mkdir(parents=True, exist_ok=True)
    cells_csv, counts_csv = OUT / 'per_image_cells.csv', OUT / 'counts.csv'
    cells = pd.read_csv(cells_csv, dtype={'animal_id': str}) if cells_csv.exists() else pd.DataFrame()
    counts = pd.read_csv(counts_csv, dtype={'animal_id': str}) if counts_csv.exists() else pd.DataFrame()
    done = set(counts.image_id) if len(counts) else set()
    todo = [r for r in manifest.itertuples(index=False) if r.image_id not in done]
    print(len(manifest) - len(todo), 'frames already done,', len(todo), 'to do')
    new_cells, new_counts = [], []
    for n, r in enumerate(tqdm(todo, desc='external frames'), 1):
        gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
        image = read_red(r.raw_path, gt)
        single, averaged = RD.predict_maps(image, net, device, tta=True)
        row = SimpleNamespace(image_id=r.image_id, animal_id=r.animal_id, region=r.region)
        for name, cfg in cfgs.items():
            pts = RD.decode(averaged if cfg.tta else single, cfg)
            interior = [p for p in pts if not bc.is_near_border(p, image.shape, bc.BORDER_PX)]
            new_counts.append({'decoder': name, 'image_id': r.image_id, 'animal_id': r.animal_id, 'split': r.split, 'region': r.region,
                               'manual_count': r.manual_count, 'dot_count': (len(gt) if gt is not None else np.nan),
                               'detections_all': len(pts), 'detections_interior': len(interior)})
            if gt is not None:
                new_cells.append(bc.score_row(name, row, gt, pts, image.shape))
        if n % 50 == 0 or n == len(todo):                                  # resumable: save every 50 frames
            cells = pd.concat([cells, pd.DataFrame(new_cells)], ignore_index=True)
            counts = pd.concat([counts, pd.DataFrame(new_counts)], ignore_index=True)
            cells.to_csv(cells_csv, index=False)
            counts.to_csv(counts_csv, index=False)
            new_cells, new_counts = [], []
    summarise()


def bootstrap_count_bias(frame, column, n_boot=5000, seed=0):
    """Pooled bias (%) of `column` against the manual count, animal-level 95% interval."""
    animals = sorted(frame.animal_id.astype(str).unique())
    sums = frame.assign(animal_id=frame.animal_id.astype(str)).groupby('animal_id')[[column, 'manual_count']].sum().loc[animals].to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    boot = [100 * (s[:, 0].sum() - s[:, 1].sum()) / s[:, 1].sum() for s in sums[draws]]
    return float(100 * (sums[:, 0].sum() - sums[:, 1].sum()) / sums[:, 1].sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarise():
    cells = pd.read_csv(OUT / 'per_image_cells.csv', dtype={'animal_id': str})
    counts = pd.read_csv(OUT / 'counts.csv', dtype={'animal_id': str})
    dfs = {name: g.reset_index(drop=True) for name, g in cells.groupby('decoder')}
    pooled = E.pooled_table(dfs)
    pooled['missed'] = [int(dfs[m].FN_missed.sum()) for m in pooled.method]
    pooled['extra_interior'] = [int(dfs[m].FP_interior.sum()) for m in pooled.method]
    pooled.to_csv(OUT / 'pooled_cells.csv', index=False)
    values, diffs = E.paired_bootstrap(dfs, reference='old')
    values.to_csv(OUT / 'values_with_ci.csv', index=False)
    diffs.to_csv(OUT / 'differences_tier1_minus_old.csv', index=False)
    by_region = pd.DataFrame([{'decoder': n, 'region': k, **bc.pooled(g)} for n, d in dfs.items() for k, g in d.groupby('region')])
    by_region.to_csv(OUT / 'by_region.csv', index=False)
    lines = ['External test on the XGB_UNetFuse data (no re-tuning). Cell level, same ruler as the paper.',
             f'frames with dots: {cells.image_id.nunique()} ; animals (groups used for the bootstrap): {cells.animal_id.nunique()} ; annotated cells: {int(dfs["tier1"].gt_count.sum())}',
             pooled[['method', 'missed', 'extra_interior', 'recall', 'precision', 'F1', 'F2']].round(2).to_string(index=False), '',
             'Values with animal-level 95% interval:', values.round(2).to_string(index=False), '',
             'TIER1 minus OLD (animal-level 95% interval):', diffs[diffs.method == 'tier1'].round(2).to_string(index=False), '',
             'By quadrant letter (cells):', by_region.round(2)[['decoder', 'region', 'FN', 'FP_interior', 'recall', 'precision', 'F2']].to_string(index=False), '']
    dots = counts[(counts.decoder == 'tier1') & counts.dot_count.notna()]
    lines += [f'Annotated dots against the manual count in the {len(dots)} frames with dots: net {int(dots.dot_count.sum() - dots.manual_count.sum()):+d} cells, '
              f'frames that differ: {int((dots.dot_count != dots.manual_count).sum())}, largest difference {int((dots.dot_count - dots.manual_count).abs().max())}', '']
    lines.append('Count agreement with the MANUAL count, all frames (detections inside the border margin included):')
    for name in ('old', 'tier1'):
        c = counts[counts.decoder == name].dropna(subset=['manual_count'])
        bias, lo, hi = bootstrap_count_bias(c, 'detections_all')
        rel = 100 * (c.detections_all - c.manual_count) / c.manual_count
        lines.append(f'  {name}: {len(c)} frames, net error {int(c.detections_all.sum() - c.manual_count.sum()):+d} cells of {int(c.manual_count.sum())}, pooled bias {bias:+.2f}% [{lo:+.2f}, {hi:+.2f}], '
                     f'per frame MAE {float((c.detections_all - c.manual_count).abs().mean()):.1f} cells, Bland-Altman bias {rel.mean():+.2f}% limits {rel.mean() - 1.96 * rel.std():+.2f}% to {rel.mean() + 1.96 * rel.std():+.2f}%')
    ev = counts[(counts.decoder == 'tier1') & (counts.split == 'eval')].dropna(subset=['manual_count'])
    lines.append(f'  of which the {len(ev)} frames of the eval folder (no dots): TIER1 net error {int(ev.detections_all.sum() - ev.manual_count.sum()):+d} cells of {int(ev.manual_count.sum())}')
    (OUT / 'summary.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'run', 'summary'])
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--animal_key', default='numeric', choices=['numeric', 'full'])
    a = ap.parse_args()
    if a.mode == 'summary':
        summarise()
        sys.exit(0)
    manifest = build_manifest(Path(a.root), a.animal_key)
    print(len(manifest), 'frames;', int((manifest.dots_path != '').sum()), 'with dots;', manifest.animal_id.nunique(), 'animal groups')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = M.load_checkpoint_model(CKPT08, device)[0]
    cfgs = configs()
    check(manifest, net, device, cfgs) if a.mode == 'check' else run(manifest, net, device, cfgs)
