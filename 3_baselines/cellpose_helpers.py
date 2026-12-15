"""Cellpose-SAM helpers shared by notebooks 01 (zero-shot) and 02 (fine-tuned on dot-derived pseudo-masks).

The network runs ONCE per image (flows + cell probability); masks for many threshold settings are then computed from the same flows.
Predicted cell positions are the centroids of the predicted masks and are scored with the common ruler (baseline_common.score_row).
"""
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from cellpose import models, dynamics

import baseline_common as bc

MIN_SIZE = 15


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_model(pretrained='cpsam'):
    """pretrained = 'cpsam' (published Cellpose-SAM), 'cpsam_v2', or the path of a fine-tuned weights file."""
    return models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=str(pretrained))


def run_network(model, image, batch_size=8):
    """Flows and cell probability of one image (no mask computation)."""
    _, flows, _ = model.eval(image, compute_masks=False, batch_size=batch_size)
    return flows[1].astype(np.float32), flows[2].astype(np.float32)


def to_masks(model, dP, cellprob, flow_threshold, cellprob_threshold, min_size=MIN_SIZE):
    return dynamics.resize_and_compute_masks(dP, cellprob, niter=200, cellprob_threshold=float(cellprob_threshold),
                                             flow_threshold=float(flow_threshold), min_size=min_size, device=model.device)


def load_gt(manifest):
    return {r.image_id: bc.extract_dot_points(r.dots_path) for r in manifest.itertuples()}


def cache_flows(model, manifest, desc='network'):
    """Run the network once per image and keep the flows in memory (about 24 MB per 1400 x 1400 image)."""
    cache = {}
    for r in tqdm(list(manifest.itertuples()), desc=desc):
        cache[r.image_id] = run_network(model, bc.read_gray(r.raw_path))
    return cache


def score_settings(model, manifest, gt, cache, settings, label):
    """Per-image rows for one (flow_threshold, cellprob_threshold) setting."""
    flow_t, cp_t = settings
    rows = []
    for r in manifest.itertuples():
        dP, cp = cache[r.image_id]
        centers = bc.mask_centroids(to_masks(model, dP, cp, flow_t, cp_t))
        rows.append(bc.score_row(label, r, gt[r.image_id], centers, (1400, 1400)))
    return pd.DataFrame(rows)


def tune_grid(model, manifest, gt, cache, flow_grid, cellprob_grid):
    """Pooled metrics for every setting of the grid, on the tuning images."""
    out = []
    combos = [(f, c) for f in flow_grid for c in cellprob_grid]
    for f, c in tqdm(combos, desc='threshold grid'):
        p = bc.pooled(score_settings(model, manifest, gt, cache, (f, c), 'grid'))
        out.append({'flow_threshold': f, 'cellprob_threshold': c, **p})
    return pd.DataFrame(out)


def evaluate(model, manifest, settings_by_label, desc='evaluation'):
    """Run on a test set: one network pass per image, then every setting in `settings_by_label` ({label: (flow, cellprob)})."""
    rows = []
    for r in tqdm(list(manifest.itertuples()), desc=desc):
        image = bc.read_gray(r.raw_path)
        gt_points = bc.extract_dot_points(r.dots_path)
        dP, cp = run_network(model, image)
        for label, (f, c) in settings_by_label.items():
            centers = bc.mask_centroids(to_masks(model, dP, cp, f, c))
            rows.append(bc.score_row(label, r, gt_points, centers, image.shape))
    return pd.DataFrame(rows)


def time_frames(model, manifest, settings, n=30, warmup=3):
    """Seconds per frame for the complete pipeline: read image + network + masks + centroids (GPU synchronised)."""
    paths = list(manifest.raw_path)[::max(1, len(manifest) // n)][:n]
    f, c = settings
    def one(path):
        t0 = time.perf_counter()
        image = bc.read_gray(path)
        dP, cp = run_network(model, image)
        centers = bc.mask_centroids(to_masks(model, dP, cp, f, c))
        sync()
        return time.perf_counter() - t0
    for p in paths[:warmup]:
        one(p)
    t = np.array([one(p) for p in paths])
    return {'frames': int(len(t)), 'mean_s': float(t.mean()), 'median_s': float(np.median(t)), 'min_s': float(t.min()), 'max_s': float(t.max()),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
