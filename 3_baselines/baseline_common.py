"""Shared code for the baseline comparison (3_baselines).

Everything that must be IDENTICAL for all methods lives here: the data splits, the dot extraction, the scoring ruler
(strict 25 px, rescue 45 px, border 35 px, greedy nearest-first matching, taken from notebook 10 of 2_decoder), the pooled metrics,
the F-beta tuning rule and the animal-level bootstrap.
"""
from pathlib import Path
import json
import re
import time

import os

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# ------------------------------------------------------------------ paths and constants
HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / 'RGC_Structured_2').is_dir()), None)
if ROOT is None:
    raise FileNotFoundError('Could not find a parent folder containing RGC_Structured_2.')
A2_ROOT = ROOT / 'RGC_Structured_2'
A1_MANIFEST = ROOT / '1_training' / 'artifacts' / 'structured1_animal_split_manifest.csv'
OUR_RESULTS_CSV = ROOT / '2_decoder' / 'artifacts' / 'tier1_refined_calibration' / 'three_way_refined_evaluation_per_image.csv'
ARTIFACTS = Path(os.environ.get('BASELINE_ARTIFACTS', HERE / 'artifacts'))     # env override is only used for quick tests
ARTIFACTS.mkdir(exist_ok=True)

STRICT_PX, RESCUE_PX, BORDER_PX = 25.0, 45.0, 35.0          # the ruler of the report
DOT_THRESHOLD, MIN_COMPONENT_AREA = 20, 1
TUNING_ANIMALS = ['15', '20', '23', '47']                    # held-out RGC-Structured animals used to tune every method
REPORTING_ANIMALS = ['18', '29', '31']                       # held-out RGC-Structured animals kept aside (not used for tuning)


# ------------------------------------------------------------------ ids, images, dots
def canonical_id(value):
    stem = Path(str(value)).stem.strip()
    stem = re.sub(r'_(centroids|regions?|dots?|dic)$', '', stem, flags=re.I).replace(' ', '')
    match = re.fullmatch(r'(\d+)-?([LR])-([CMP])-?(\d+)', stem, re.I)
    if match is None:
        return None
    animal, side, region, frame = match.groups()
    return f'{int(animal):02d}-{side.upper()}-{region.upper()}-{int(frame):02d}'


def read_gray(path):
    """Same grayscale conversion that the network pipeline (notebooks 10/13) used."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def extract_dot_points(path, threshold=DOT_THRESHOLD, min_area=MIN_COMPONENT_AREA):
    image = read_gray(path)
    n, _, stats, centers = cv2.connectedComponentsWithStats((image > threshold).astype(np.uint8), connectivity=8)
    pts = [centers[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.asarray(pts, np.float32).reshape(-1, 2)


def _collect(folder, exts):
    found = {}
    folder = Path(folder)
    if folder.exists():
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in exts:
                image_id = canonical_id(path.name)
                if image_id is not None and image_id not in found:
                    found[image_id] = path.resolve()
    return found


# ------------------------------------------------------------------ manifests
def manifest_structured2():
    """The 264 RGC-Structured-2 test images (never used for training or tuning)."""
    raw = _collect(A2_ROOT / 'images', ('.tif', '.tiff'))
    dots = _collect(A2_ROOT / 'dots', ('.png',))
    counts = pd.read_csv(A2_ROOT / 'rgc_structured_cell_counts_2.csv')
    counts.columns = [c.strip() for c in counts.columns]
    counts['image_id'] = counts['image_name'].map(canonical_id)
    m = counts[['image_id']].dropna().drop_duplicates('image_id').copy()
    m['raw_path'] = m.image_id.map(raw)
    m['dots_path'] = m.image_id.map(dots)
    m = m.dropna().sort_values('image_id').reset_index(drop=True)
    parts = m.image_id.str.split('-')
    m['animal_id'], m['region'] = parts.str[0], parts.str[2]
    return m


def manifest_structured1():
    """RGC-Structured with the split used for the network: 'train' (26 animals), 'tune' (4 animals), 'report' (3 animals)."""
    m = pd.read_csv(A1_MANIFEST)
    fix = lambda p, kind: p if Path(p).exists() else str(ROOT / 'RGC_Structured' / ('images' if kind == 'raw' else 'dots') / re.split(r'[\\/]', str(p))[-1])
    m['raw_path'] = [fix(p, 'raw') for p in m.raw_path]
    m['dots_path'] = [fix(p, 'dots') for p in m.dots_path]
    m['animal_id'] = m.animal_id.astype(int).astype(str)
    role = np.where(m.split == 'train', 'train', np.where(m.animal_id.isin(TUNING_ANIMALS), 'tune', 'report'))
    m['role'] = role
    assert m[m.role == 'tune'].animal_id.nunique() == len(TUNING_ANIMALS), 'tuning animals not found in the manifest'
    return m[['image_id', 'animal_id', 'region', 'raw_path', 'dots_path', 'role']].reset_index(drop=True)


# ------------------------------------------------------------------ scoring ruler (copied from 2_decoder notebook 10)
def match_greedy_nearest(gt, pred, tolerance):
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    pred = np.asarray(pred, np.float32).reshape(-1, 2)
    if len(gt) == 0 or len(pred) == 0:
        return [], list(range(len(gt))), list(range(len(pred)))
    distances = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    gi, pi = np.where(distances <= tolerance)
    order = np.argsort(distances[gi, pi])
    used_g, used_p, matches = set(), set(), []
    for k in order:
        g, p = int(gi[k]), int(pi[k])
        if g in used_g or p in used_p:
            continue
        used_g.add(g); used_p.add(p); matches.append((g, p, float(distances[g, p])))
    return matches, [i for i in range(len(gt)) if i not in used_g], [i for i in range(len(pred)) if i not in used_p]


def is_near_border(point, shape, margin):
    x, y = point
    h, w = shape
    return x < margin or y < margin or x > (w - margin) or y > (h - margin)


def match_refined(gt, pred, image_shape, strict=STRICT_PX, rescue=RESCUE_PX, border=BORDER_PX):
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    pred = np.asarray(pred, np.float32).reshape(-1, 2)
    strict_matches, ug, up = match_greedy_nearest(gt, pred, strict)
    if ug and up:
        local, lug, lup = match_greedy_nearest(gt[ug], pred[up], rescue)
        rescue_matches = [(ug[g], up[p], d) for g, p, d in local]
        ug, up = [ug[i] for i in lug], [up[i] for i in lup]
    else:
        rescue_matches = []
    border_pred = [i for i in up if is_near_border(pred[i], image_shape, border)]
    interior_pred = [i for i in up if i not in border_pred]
    return {'strict_matches': strict_matches, 'rescue_matches': rescue_matches, 'unmatched_gt': ug,
            'interior_unmatched_pred': interior_pred, 'border_unmatched_pred': border_pred}


def score_row(method, row, gt_points, pred_points, shape, seconds=np.nan):
    """One per-image result row with the same columns as the report's CSV."""
    m = match_refined(gt_points, pred_points, shape)
    ts, tr = len(m['strict_matches']), len(m['rescue_matches'])
    return {'decoder': method, 'image_id': row.image_id, 'animal_id': row.animal_id, 'region': row.region,
            'gt_count': len(gt_points), 'predicted_count': len(pred_points),
            'TP_strict': ts, 'TP_rescued': tr, 'TP_total': ts + tr, 'FN_missed': len(m['unmatched_gt']),
            'FP_interior': len(m['interior_unmatched_pred']), 'FP_border_ignored': len(m['border_unmatched_pred']),
            'seconds': seconds,
            'gt_points_xy': json.dumps(np.asarray(gt_points).round(2).tolist()),
            'predicted_centroids_xy': json.dumps(np.asarray(pred_points).round(2).tolist())}


# ------------------------------------------------------------------ metrics, tuning, bootstrap
def pooled(df):
    """Pooled counts and metrics. Precision uses interior additional detections only (as in the report)."""
    tp, fn, fp, fb = (int(df[c].sum()) for c in ('TP_total', 'FN_missed', 'FP_interior', 'FP_border_ignored'))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f = lambda beta: (1 + beta ** 2) * p * r / max(beta ** 2 * p + r, 1e-12)
    return {'TP': tp, 'FN': fn, 'FP_interior': fp, 'FP_border': fb, 'precision': 100 * p, 'recall': 100 * r, 'F1': 100 * f(1), 'F2': 100 * f(2),
            'count_bias_pct': 100 * (df.predicted_count.sum() - fb - df.gt_count.sum()) / df.gt_count.sum()}


def mask_centroids(labels):
    """(x, y) centroid of every labelled region of an integer mask image."""
    labels = np.asarray(labels)
    n = int(labels.max())
    if n == 0:
        return np.zeros((0, 2), np.float32)
    idx = np.arange(1, n + 1)
    centers = np.asarray(ndi.center_of_mass(np.ones(labels.shape, np.float32), labels, idx), np.float32).reshape(-1, 2)   # (y, x)
    present = np.bincount(labels.ravel(), minlength=n + 1)[1:] > 0
    return centers[present][:, ::-1].copy()


def dots_to_pseudo_masks(points, shape, radius):
    """Dot supervision -> instance labels for mask-based baselines: a disk of `radius` px around each dot.
    Every pixel belongs to its NEAREST dot, so disks never overlap (they are clipped where cells touch)."""
    labels = np.zeros(shape, np.int32)
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return labels
    seed = np.ones(shape, bool)
    xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, shape[1] - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, shape[0] - 1)
    seed[ys, xs] = False
    dist, (iy, ix) = ndi.distance_transform_edt(seed, return_indices=True)
    ident = np.zeros(shape, np.int32)
    ident[ys, xs] = np.arange(1, len(pts) + 1, dtype=np.int32)       # later dots overwrite earlier ones at identical pixels
    nearest = ident[iy, ix]
    labels[dist <= radius] = nearest[dist <= radius]
    return labels


def select_best(grid, beta_col='F2'):
    """Row of the tuning grid with the highest score (ties -> fewer settings changes are not considered, first wins)."""
    return grid.loc[grid[beta_col].idxmax()]


def bootstrap_by_animal(df, metric_fn, n_boot=5000, seed=0):
    """Animal-level cluster bootstrap (images of one animal are not independent). Returns (value, lo, hi)."""
    animals = sorted(df.animal_id.unique())
    groups = {a: df[df.animal_id == a] for a in animals}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(animals), (n_boot, len(animals)))
    vals = [metric_fn(pd.concat([groups[animals[i]] for i in d])) for d in draws]
    return metric_fn(df), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


class Stopwatch:
    """Wall-clock timing with an optional GPU synchronisation."""
    def __init__(self, sync=None):
        self.sync = sync or (lambda: None)
    def __enter__(self):
        self.sync(); self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        self.sync(); self.seconds = time.perf_counter() - self.t0
