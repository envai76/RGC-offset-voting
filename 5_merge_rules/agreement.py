"""Agreement of the counts with the reference, and what a good count hides (CPU only, reads saved per-image results).

For every method and every frame: predicted count = predicted detections minus the detections near the frame border (border convention of the
ruler); reference = the annotated dots of the frame (after the audit of the laboratory spreadsheets). Bland-Altman on the relative difference
per frame (bias and 95% limits of agreement), the pooled count error in cells, and next to it the cell-by-cell errors (missed + extra):
a count can be right because missed cells and extra detections cancel.

    python agreement.py
Output: artifacts/agreement/ (tables, figure).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '4_ablation_and_external'))
import rgc_eval as E                                   # noqa: E402  (puts 3_baselines on the path)
import baseline_common as bc                           # noqa: E402

OUT = HERE / 'artifacts' / 'agreement'
OUT.mkdir(parents=True, exist_ok=True)


def load_methods():
    ours = pd.read_csv(bc.OUR_RESULTS_CSV, dtype={'animal_id': str})
    zs = pd.read_csv(bc.ARTIFACTS / 'cellpose_sam_zero_shot_v2' / 'cellpose_sam_zero_shot_structured2_per_image.csv', dtype={'animal_id': str})
    ft = pd.read_csv(bc.ARTIFACTS / 'cellpose_sam_finetuned_dots_v2' / 'cellpose_sam_finetuned_structured2_per_image.csv', dtype={'animal_id': str})
    pick = lambda d, name: d[d.decoder == name].set_index('image_id')
    return {'OLD': pick(ours, 'old'), 'TIER1': pick(ours, 'tier1'), 'Refined TIER1': pick(ours, 'tier1_refined'),
            'Cellpose-SAM zero-shot (F2)': pick(zs, 'cellpose_sam_zs_F2'), 'Cellpose-SAM fine-tuned': pick(ft, 'cellpose_sam_ft_F2')}


def bland_altman(df, reference='gt_count'):
    predicted = df.predicted_count - df.FP_border_ignored
    ref = df[reference]
    rel = 100 * (predicted - ref) / ref
    mean, sd = float(rel.mean()), float(rel.std(ddof=1))
    return {'bias_%': mean, 'sd_%': sd, 'loa_low_%': mean - 1.96 * sd, 'loa_high_%': mean + 1.96 * sd}, rel


def animal_bootstrap_bias(df, n_boot=5000, seed=0):
    """Animal-level interval of the pooled count bias (%), same resampling scheme as the rest of the paper."""
    animals = sorted(df.animal_id.unique())
    per = df.assign(pred=df.predicted_count - df.FP_border_ignored).groupby('animal_id')[['pred', 'gt_count']].sum().loc[animals].to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    s = per[draws].sum(1)
    boot = 100 * (s[:, 0] - s[:, 1]) / s[:, 1]
    return np.percentile(boot, [2.5, 97.5])


def main():
    methods = load_methods()
    rows, rel_all = [], {}
    for name, df in methods.items():
        d = df.reset_index()
        ba, rel = bland_altman(d)
        rel_all[name] = (d.gt_count.to_numpy(), rel.to_numpy())
        pooled_pred = int((d.predicted_count - d.FP_border_ignored).sum())
        gt = int(d.gt_count.sum())
        lo, hi = animal_bootstrap_bias(d)
        row = {'method': name, 'frames': len(d), 'annotated cells': gt, 'predicted (interior)': pooled_pred, 'net count error (cells)': pooled_pred - gt,
               'pooled bias %': 100 * (pooled_pred - gt) / gt, 'pooled bias lo %': lo, 'pooled bias hi %': hi,
               'missed': int(d.FN_missed.sum()), 'extra interior': int(d.FP_interior.sum()), 'missed + extra': int(d.FN_missed.sum() + d.FP_interior.sum()), **ba}
        if 'csv_count' in d:
            b2, _ = bland_altman(d, 'csv_count')
            row['bias % against the laboratory spreadsheet'] = b2['bias_%']
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'count_agreement.csv', index=False)
    print(table.round(2).to_string(index=False))
    regions = []
    for name, df in methods.items():
        d = df.reset_index()
        for region, g in d.groupby('region'):
            ba, _ = bland_altman(g)
            regions.append({'method': name, 'region': region, 'bias_%': ba['bias_%'], 'missed': int(g.FN_missed.sum()), 'extra interior': int(g.FP_interior.sum()),
                            'net count error': int((g.predicted_count - g.FP_border_ignored - g.gt_count).sum())})
    pd.DataFrame(regions).to_csv(OUT / 'count_agreement_by_region.csv', index=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(rel_all), figsize=(4 * len(rel_all), 3.8), sharey=True)
        for ax, (name, (gt, rel)) in zip(axes, rel_all.items()):
            ax.scatter(gt, rel, s=8, alpha=.5, color='#1f4e79')
            m, s = rel.mean(), rel.std(ddof=1)
            for y, ls in ((m, '-'), (m + 1.96 * s, '--'), (m - 1.96 * s, '--')):
                ax.axhline(y, color='#c0392b', ls=ls, lw=1)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel('annotated cells in the frame')
            ax.grid(alpha=.3)
        axes[0].set_ylabel('count difference (% of annotated)')
        plt.tight_layout()
        plt.savefig(OUT / 'fig_bland_altman.png', dpi=200)
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(table))
        ax.bar(x - 0.2, table['missed'], 0.4, label='missed cells', color='#c0392b')
        ax.bar(x + 0.2, table['extra interior'], 0.4, label='extra detections', color='#e1a15e')
        ax.plot(x, table['net count error (cells)'], 'ko-', label='net count error (extra - missed)')
        ax.set_xticks(x)
        ax.set_xticklabels(table.method, rotation=20, ha='right', fontsize=8)
        ax.legend()
        ax.grid(alpha=.3)
        ax.set_ylabel('cells')
        plt.tight_layout()
        plt.savefig(OUT / 'fig_count_vs_cell_errors.png', dpi=200)
    except Exception as exc:
        print('figure not made:', exc)


if __name__ == '__main__':
    main()
