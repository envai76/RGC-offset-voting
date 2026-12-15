"""Merge rules for the peaks of the vote map: fixed radius, frame-level adaptive radius, peak-level adaptive radius.

Question: does letting the merge radius follow the predicted local cell spacing at each peak (the TIER1 rule) help where it should, i.e. for
cells that really lie close together, and what does it cost in additional detections?

Fixed checkpoint: method 08, EMA weights of fine-tuning epoch 40 (the network behind OLD / TIER1 / refined TIER1). No training.
Everything except the merge radius is the same TIER1 structure: four-flip averaging, mask-weighted votes, local threshold.
  fixed : one radius for all peaks and frames (the radius itself is tuned)
  frame : radius = merge_factor x median predicted spacing of the frame (one radius per frame)
  peak  : radius = merge_factor x predicted spacing at each peak (TIER1)
Each rule is tuned separately on the four tuning animals (RGC-Structured, 96 frames) with the same ruler and the same selection rule (F2), then
applied unchanged to the 264 test frames (RGC-Structured-2). Then, on the test frames, pairs of annotated cells that lie close together are
examined: how often both cells are found separately, how often they are lost as one, and what the rule costs in additional detections.

Modes (run from this folder):
  python merge_rules.py gpu       # tuning + test decoding (needs the GPU, about 1.5 hours)
  python merge_rules.py analyse   # close-pair analysis from the saved per-image results (CPU, minutes)
Options: --limit N (only N frames, writes to artifacts_smoke), --cpu (force the CPU)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '4_ablation_and_external'))
import rgc_data as D                                   # noqa: E402
import rgc_decode as RD                                # noqa: E402
import rgc_eval as E                                   # noqa: E402  (also puts 3_baselines on the path)
import baseline_common as bc                           # noqa: E402

GRID = {'mask_threshold': [0.30, 0.35, 0.45], 'std_factor': [1.5, 2.0, 2.5], 'peak_distance': [5, 7]}
FIXED_RADII = [6.0, 8.0, 10.0, 12.0, 14.4, 16.0, 18.0]            # pixels (the decoder clips radii to 6..18)
MERGE_FACTORS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]     # 0.10 reaches the floor of 6 px for every spacing
RULES = {'fixed': FIXED_RADII, 'frame': MERGE_FACTORS, 'peak': MERGE_FACTORS}
PAIR_DISTANCES = [15, 20, 25, 36]                                  # px: pairs of annotated cells closer than this are 'close pairs'
NEAR_PX = 30.0                                                     # an extra detection within this distance of an annotated cell
CKPT08 = D.V2_ARTIFACTS / 'training' / '08_geometry_consistent_finetune' / 'latest.pth'
COUNT_COLUMNS = E.COUNT_COLUMNS                                    # TP_total, FN_missed, FP_interior, FP_border_ignored, predicted_count, gt_count


def out_dir(limit):
    d = HERE / ('artifacts_smoke' if limit else 'artifacts')
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ decoding with a chosen merge rule
def radii_for(rule, param, peaks, pred, valid):
    n = len(peaks)
    if rule == 'fixed':
        return np.full(n, float(np.clip(param, 6, 18)), np.float32)
    if rule == 'frame':
        values = pred['scale'][valid]
        spacing = D.MIN_SCALE_PX + (float(np.median(values)) if len(values) else 0.5) * (D.MAX_SCALE_PX - D.MIN_SCALE_PX)
        return np.full(n, float(np.clip(param * spacing, 6, 18)), np.float32)
    if rule == 'peak':
        return np.array([RD.per_peak_radius(p, pred['scale'], param) for p in peaks], np.float32)
    raise ValueError(rule)


def decode(pred, rule, params):
    """params: dict(mask_threshold, std_factor, peak_distance, param) -> merged centres (N, 2)."""
    smooth, valid = RD.build_votes(pred, params['mask_threshold'], True)
    peaks = RD.find_peaks(smooth, params['std_factor'], params['peak_distance'], True, 64)
    if len(peaks) == 0:
        return peaks
    return RD.merge_centers_local_radius(peaks, radii_for(rule, params['param'], peaks, pred, valid))


def counts(points, gt, shape):
    m = bc.match_refined(gt, points, shape)
    return np.array([len(m['strict_matches']) + len(m['rescue_matches']), len(m['unmatched_gt']), len(m['interior_unmatched_pred']),
                     len(m['border_unmatched_pred']), len(points), len(gt)], float)


def load_network(device):
    import rgc_model as M
    return M.load_checkpoint_model(CKPT08, device)[0]


def get_device(force_cpu):
    import torch
    return torch.device('cpu' if force_cpu or not torch.cuda.is_available() else 'cuda')


# ------------------------------------------------------------------ tuning
def tune(limit=None, force_cpu=False):
    out = out_dir(limit)
    done = out / 'tuned_rules.json'
    if done.exists():
        print('tuning already done:', done)
        return json.loads(done.read_text())
    device = get_device(force_cpu)
    net = load_network(device)
    manifest = E.tuning_manifest()
    if limit:
        manifest = manifest.head(limit)
    sums = {}
    t0 = time.time()
    for n, row in enumerate(manifest.itertuples(index=False), 1):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        _, pred = RD.predict_maps(image, net, device, tta=True)
        for mt in GRID['mask_threshold']:
            smooth, valid = RD.build_votes(pred, mt, True)
            for sd in GRID['std_factor']:
                for pk in GRID['peak_distance']:
                    peaks = RD.find_peaks(smooth, sd, pk, True, 64)
                    for rule, values in RULES.items():
                        for v in values:
                            points = RD.merge_centers_local_radius(peaks, radii_for(rule, v, peaks, pred, valid)) if len(peaks) else peaks
                            key = (rule, mt, sd, pk, v)
                            sums[key] = sums.get(key, 0) + counts(points, gt, image.shape)
        print(f'tuning frame {n}/{len(manifest)}  {time.time() - t0:.0f} s', flush=True)
    rows = []
    for (rule, mt, sd, pk, v), s in sums.items():
        m = {k: float(x) for k, x in E._metrics_from_sums(s).items()}
        rows.append({'rule': rule, 'mask_threshold': mt, 'std_factor': sd, 'peak_distance': pk, 'param': v, **dict(zip(
            ['TP', 'FN', 'FP_interior', 'FP_border', 'predicted', 'gt'], s)), **m})
    table = pd.DataFrame(rows)
    best = {}
    for rule in RULES:
        g = table[table.rule == rule].sort_values(['F2', 'F1'], ascending=False)
        g.to_csv(out / f'tuning_grid_{rule}.csv', index=False)
        b = g.iloc[0]
        best[rule] = {'mask_threshold': float(b.mask_threshold), 'std_factor': float(b.std_factor), 'peak_distance': int(b.peak_distance),
                      'param': float(b.param), 'tuning_F2': float(b.F2), 'tuning_F1': float(b.F1), 'tuning_recall': float(b.recall),
                      'tuning_precision': float(b.precision), 'tuning_missed': int(b.FN), 'tuning_extra_interior': int(b.FP_interior)}
        grids = {'mask_threshold': GRID['mask_threshold'], 'std_factor': GRID['std_factor'], 'peak_distance': GRID['peak_distance'], 'param': RULES[rule]}
        for k, vals in grids.items():
            if best[rule][k] in (min(vals), max(vals)):
                print(f'  note: {rule}: best {k} = {best[rule][k]} is on the edge of {vals}')
    done.write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=2))
    return best


# ------------------------------------------------------------------ test
def test(best, limit=None, force_cpu=False):
    out = out_dir(limit)
    csv = out / 'structured2_per_image_rules.csv'
    if csv.exists():
        print('test decoding already done:', csv)
        return pd.read_csv(csv, dtype={'animal_id': str})
    device = get_device(force_cpu)
    net = load_network(device)
    manifest = E.test_manifest()
    if limit:
        manifest = manifest.head(limit)
    rows, t0 = [], time.time()
    for n, row in enumerate(manifest.itertuples(index=False), 1):
        image = bc.read_gray(row.raw_path)
        gt = bc.extract_dot_points(row.dots_path)
        _, pred = RD.predict_maps(image, net, device, tta=True)
        for rule in RULES:
            points = decode(pred, rule, best[rule])
            rows.append(bc.score_row(rule, row, gt, points, image.shape))
        print(f'test frame {n}/{len(manifest)}  {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    return df


def pooled_and_bootstrap(df, out):
    dfs = {r: df[df.decoder == r].reset_index(drop=True) for r in RULES}
    pooled = E.pooled_table(dfs)
    pooled.to_csv(out / 'structured2_pooled.csv', index=False)
    values, diffs = E.paired_bootstrap(dfs, reference='peak')
    values.to_csv(out / 'structured2_values_with_ci.csv', index=False)
    diffs.to_csv(out / 'structured2_differences_vs_peak.csv', index=False)
    return pooled, values, diffs


# ------------------------------------------------------------------ close pairs
def image_shapes():
    shapes = {}
    for row in bc.manifest_structured2().itertuples(index=False):
        w, h = Image.open(row.raw_path).size
        shapes[row.image_id] = (h, w)
    return shapes


def pair_outcomes(gt, found, distances):
    """For every distance: number of pairs of annotated cells closer than it, and how many have both / one / none of the two cells found."""
    res = {}
    tree = cKDTree(gt) if len(gt) else None
    for dist in distances:
        pairs = np.array(sorted(tree.query_pairs(dist)), int).reshape(-1, 2) if tree is not None else np.zeros((0, 2), int)
        n_found = found[pairs[:, 0]].astype(int) + found[pairs[:, 1]].astype(int) if len(pairs) else np.zeros(0, int)
        res[dist] = {'pairs': len(pairs), 'both_found': int((n_found == 2).sum()), 'one_found': int((n_found == 1).sum()), 'none_found': int((n_found == 0).sum())}
    return res, tree


def close_pair_table(df, shapes):
    rows = []
    for r in df.itertuples(index=False):
        gt = np.asarray(json.loads(r.gt_points_xy), np.float32).reshape(-1, 2)
        pred = np.asarray(json.loads(r.predicted_centroids_xy), np.float32).reshape(-1, 2)
        m = bc.match_refined(gt, pred, shapes[r.image_id])
        found = np.ones(len(gt), bool)
        found[m['unmatched_gt']] = False
        res, tree = pair_outcomes(gt, found, PAIR_DISTANCES)
        extras = pred[m['interior_unmatched_pred']]
        near = np.zeros(len(extras), bool)
        near_pair = np.zeros(len(extras), bool)
        if len(extras) and len(gt):
            near = np.min(np.linalg.norm(extras[:, None, :] - gt[None, :, :], axis=2), axis=1) <= NEAR_PX
            pair_members = np.zeros(len(gt), bool)
            for i, j in tree.query_pairs(25):
                pair_members[i] = pair_members[j] = True
            if pair_members.any():
                near_pair = np.min(np.linalg.norm(extras[:, None, :] - gt[pair_members][None, :, :], axis=2), axis=1) <= NEAR_PX
        row = {'rule': r.decoder, 'image_id': r.image_id, 'animal_id': str(r.animal_id), 'region': r.region, 'missed': len(m['unmatched_gt']),
               'extra_interior': len(extras), 'extra_next_to_a_cell': int(near.sum()), 'extra_isolated': int((~near).sum()),
               'extra_near_a_close_pair': int(near_pair.sum())}
        for dist, v in res.items():
            for k, x in v.items():
                row[f'{k}_{dist}px'] = x
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_differences(table, columns, reference='peak', n_boot=5000, seed=0):
    animals = sorted(table.animal_id.unique())
    per = {rule: g.groupby('animal_id')[columns].sum().loc[animals].to_numpy(float) for rule, g in table.groupby('rule')}
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    rows = []
    for rule, arr in per.items():
        if rule == reference:
            continue
        point = arr.sum(0) - per[reference].sum(0)
        boot = arr[draws].sum(1) - per[reference][draws].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for i, c in enumerate(columns):
            rows.append({'rule': rule, 'minus': reference, 'quantity': c, 'difference_cells': point[i], 'lo': lo[i], 'hi': hi[i],
                         'excludes_zero': bool(lo[i] > 0 or hi[i] < 0)})
    return pd.DataFrame(rows)


def analyse(limit=None):
    out = out_dir(limit)
    df = pd.read_csv(out / 'structured2_per_image_rules.csv', dtype={'animal_id': str})
    pooled, values, diffs = pooled_and_bootstrap(df, out)
    table = close_pair_table(df, image_shapes())
    table.to_csv(out / 'per_image_close_pairs.csv', index=False)
    sums = table.drop(columns=['image_id', 'animal_id', 'region']).groupby('rule').sum()
    lines = ['Merge rules on RGC-Structured-2 (cells; animal-level 95% intervals in structured2_differences_vs_peak.csv)', '', pooled.round(2).to_string(index=False), '']
    summary_rows = []
    for dist in PAIR_DISTANCES:
        for rule in RULES:
            s = sums.loc[rule]
            n = s[f'pairs_{dist}px']
            summary_rows.append({'pair_distance_px': dist, 'rule': rule, 'pairs': int(n), 'both_found': int(s[f'both_found_{dist}px']),
                                 'one_found': int(s[f'one_found_{dist}px']), 'none_found': int(s[f'none_found_{dist}px']),
                                 'both_found_%': 100 * s[f'both_found_{dist}px'] / max(n, 1)})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / 'close_pairs_summary.csv', index=False)
    lines += ['Close pairs of annotated cells (both found separately / one found = the pair was merged or one cell lost / none):', summary.round(2).to_string(index=False), '']
    cost = sums[['missed', 'extra_interior', 'extra_next_to_a_cell', 'extra_isolated', 'extra_near_a_close_pair']]
    cost.to_csv(out / 'extras_by_type.csv')
    lines += ['Cost: extra detections by type (next to a cell = within 30 px of an annotated cell; near a close pair = within 30 px of a cell of a pair closer than 25 px):', cost.to_string(), '']
    columns = ['missed', 'extra_interior', 'extra_next_to_a_cell', 'extra_near_a_close_pair'] + [f'{k}_{d}px' for d in PAIR_DISTANCES for k in ('both_found', 'one_found')]
    boot = bootstrap_differences(table, columns)
    boot.to_csv(out / 'close_pairs_differences_vs_peak.csv', index=False)
    lines += ['Difference to the peak rule (cells, animal-level 95% interval; only rows whose interval excludes zero):',
              boot[boot.excludes_zero].round(1).to_string(index=False), '']
    by_region = table.groupby(['rule', 'region'])[['pairs_25px', 'both_found_25px', 'one_found_25px', 'missed', 'extra_interior']].sum()
    by_region.to_csv(out / 'close_pairs_by_region_25px.csv')
    lines += ['Pairs closer than 25 px by region:', by_region.to_string()]
    (out / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    try:
        figure(summary, cost, out)
    except Exception as exc:                    # a figure must never stop the analysis
        print('figure not made:', exc)


def figure(summary, cost, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'fixed': '#9aa5b1', 'frame': '#e1a15e', 'peak': '#1f4e79'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.26
    for i, rule in enumerate(RULES):
        s = summary[summary.rule == rule]
        axes[0].bar(np.arange(len(s)) + (i - 1) * width, s['both_found_%'], width, label=rule, color=colors[rule])
    axes[0].set_xticks(range(len(PAIR_DISTANCES)))
    axes[0].set_xticklabels([f'< {d} px' for d in PAIR_DISTANCES])
    axes[0].set_ylabel('pairs with both cells found separately (%)')
    axes[0].set_ylim(min(summary['both_found_%']) - 3, 100)
    axes[0].legend()
    axes[0].set_title('close pairs of annotated cells')
    axes[1].bar(range(len(cost)), cost.extra_interior, color=[colors[r] for r in cost.index])
    axes[1].set_xticks(range(len(cost)))
    axes[1].set_xticklabels(cost.index)
    axes[1].set_ylabel('extra interior detections (cells)')
    axes[1].set_title('cost')
    plt.tight_layout()
    plt.savefig(out / 'fig_merge_rules.png', dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['gpu', 'analyse'])
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--cpu', action='store_true')
    a = parser.parse_args()
    if a.mode == 'gpu':
        best = tune(a.limit, a.cpu)
        test(best, a.limit, a.cpu)
        analyse(a.limit)
    else:
        analyse(a.limit)
