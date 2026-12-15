"""Bland-Altman plots for the external XGB_UNetFuse images (no network is run; it reads the per-frame files).

Reads artifacts/external_xgb_metrics/frames.csv (our network: old, tier1) and frames_cellpose.csv (cp_zeroshot, cp_finetuned) if it exists.
Run (seconds, no GPU):   python external_bland_altman.py            [--count interior|all] [--ylim 150] [--xlim 650]

Layout (as in the XGB-UNetFuse figure): one scatter per method with the numbers in a panel to its right; ALL scatters share the same x and y range,
so the closeness to the zero line can be compared by eye. Points are coloured by the region = last character of the file name (1 Central, 2 Middle, 3 Peripheral), as in the group's notebook.
In every scatter: dashed black = mean difference, dash-dot purple/brown = largest under- and over-estimation, dotted wedges = +-10% and +-15% of the manual count.

x axis: mean of the predicted and the MANUAL count of a frame; y axis: predicted minus manual (positive = the method counted more).
--count interior (default): predicted count = interior detections (the cells the ruler counts, as in the paper's agreement table), the 893 frames with dots.
--count all: all detections of a frame, border included, 923 frames (the 30 frames of the eval folder have a manual count but no dots).
Writes bland_altman_cells.png/.pdf (difference in cells), bland_altman_relative.png/.pdf (difference in % of the manual count) and bland_altman_stats.csv.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / 'artifacts' / 'external_xgb_metrics'
LABELS = {'old': 'Ours, count-oriented (OLD)', 'tier1': 'Ours, recall-oriented (TIER1)',
          'cp_zeroshot': 'Cellpose-SAM zero-shot', 'cp_finetuned': 'Cellpose-SAM fine-tuned on dots'}
# the LAST character of the file name (frame number in `10ld1`) is the retinal region, as in the group's notebook bland_altman_plots_light_unet.ipynb
# (extract_region: 1 = Central, 2 = Middle, 3 = Peripheral; colours blue / green / red as there)
REGIONS = {'1': ('Central', '#1f5fa8'), '2': ('Middle', '#2a9d3f'), '3': ('Peripheral', '#d62828')}


def icc21(x, y):
    d = np.column_stack([x, y]).astype(float)
    n, k = d.shape
    g = d.mean()
    msr = k * ((d.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - g) ** 2).sum() / (k - 1)
    mse = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + g) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def prepare(count):
    parts = [pd.read_csv(p, dtype={'animal_id': str}) for p in (OUT / 'frames.csv', OUT / 'frames_cellpose.csv') if p.exists()]
    frames = pd.concat(parts, ignore_index=True).dropna(subset=['manual_count'])
    if count == 'interior':
        frames = frames.dropna(subset=['TP', 'FP_interior'])
        frames['pred'] = frames.TP + frames.FP_interior
    else:
        frames['pred'] = frames.detections_all
    frames['manual'] = frames.manual_count.astype(float)
    frames['diff'] = frames.pred - frames.manual
    frames['mean'] = (frames.pred + frames.manual) / 2
    frames['rel'] = 100 * frames['diff'] / frames.manual
    return frames


def numbers(f):
    d, r = f['diff'].to_numpy(), f.rel.to_numpy()
    sd = float(r.std(ddof=1))
    return {'frames': len(f), 'net_error_cells': float(d.sum()), 'pooled_bias_pct': float(100 * d.sum() / f.manual.sum()), 'mean_diff_cells': float(d.mean()),
            'MAE_cells': float(np.abs(d).mean()), 'MAPE_pct': float(np.abs(r).mean()), 'RMSE_cells': float(np.sqrt((d ** 2).mean())),
            'underestimation_cells': float(d.min()), 'overestimation_cells': float(d.max()),
            'BA_bias_pct': float(r.mean()), 'BA_lower_pct': float(r.mean() - 1.96 * sd), 'BA_upper_pct': float(r.mean() + 1.96 * sd),
            'within_10pct': float(100 * (np.abs(r) <= 10).mean()), 'within_15pct': float(100 * (np.abs(r) <= 15).mean()),
            'pearson_r': float(np.corrcoef(f.pred, f.manual)[0, 1]), 'ICC21': float(icc21(f.pred, f.manual))}


def panel_text(s, kind):
    rows = [('frames', f'{s["frames"]}'), ('mean diff', f'{s["mean_diff_cells"]:+.1f} cells'), ('net error', f'{s["net_error_cells"]:+,.0f} cells'),
            ('pooled bias', f'{s["pooled_bias_pct"]:+.2f} %'), ('MAE', f'{s["MAE_cells"]:.1f} cells'), ('MAPE', f'{s["MAPE_pct"]:.2f} %'), ('RMSE', f'{s["RMSE_cells"]:.1f} cells'),
            ('under-est.', f'{s["underestimation_cells"]:+.0f} cells'), ('over-est.', f'{s["overestimation_cells"]:+.0f} cells'),
            ('BA bias', f'{s["BA_bias_pct"]:+.2f} %'), ('BA limits', f'{s["BA_lower_pct"]:+.1f} / {s["BA_upper_pct"]:+.1f} %'),
            ('within 10 %', f'{s["within_10pct"]:.1f} % of frames'), ('within 15 %', f'{s["within_15pct"]:.1f} % of frames'),
            ('Pearson r', f'{s["pearson_r"]:.3f}'), ('ICC(2,1)', f'{s["ICC21"]:.3f}')]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', choices=['interior', 'all'], default='interior')
    ap.add_argument('--ylim', type=float, default=None, help='half-height of the shared y axis in cells (default: from the data)')
    ap.add_argument('--xlim', type=float, default=None, help='shared right end of the x axis (default: from the data)')
    args = ap.parse_args()
    frames = prepare(args.count)
    names = [n for n in LABELS if n in set(frames.decoder)]
    n_cols = 2
    n_rows = int(np.ceil(len(names) / n_cols))
    x_max = args.xlim or float(np.ceil(frames['mean'].max() / 50) * 50 + 25)
    y_cells = args.ylim or float(np.ceil(frames['diff'].abs().max() / 25) * 25 + 10)
    y_rel = args.ylim or float(np.ceil(frames.rel.abs().max() / 10) * 10 + 5)
    stats = []
    for kind in ('cells', 'relative'):
        fig = plt.figure(figsize=(21, 7.2 * n_rows))
        gs = GridSpec(n_rows, 2 * n_cols, figure=fig, width_ratios=[4, 1.25] * n_cols, wspace=0.12, hspace=0.22)
        first = None
        for i, name in enumerate(names):
            r, c = divmod(i, n_cols)
            ax = fig.add_subplot(gs[r, 2 * c], sharex=first, sharey=first)
            first = first or ax
            side = fig.add_subplot(gs[r, 2 * c + 1])
            f = frames[frames.decoder == name]
            y = f['diff'] if kind == 'cells' else f.rel
            for letter, (label, colour) in REGIONS.items():
                m = f.image_id.astype(str).str[-1].eq(letter).to_numpy()
                ax.scatter(f['mean'][m], y[m], s=16, alpha=0.7, color=colour, linewidths=0, zorder=3)
            s = numbers(f)
            s_row = {'decoder': name, 'count': args.count, **s}
            stats.append(s_row)
            xs = np.array([0, x_max])
            if kind == 'cells':
                ax.plot(xs, 0.10 * xs, ls=':', color='#2a7f2a', lw=1.2)
                ax.plot(xs, -0.10 * xs, ls=':', color='#2a7f2a', lw=1.2)
                ax.plot(xs, 0.15 * xs, ls=':', color='#d9a400', lw=1.2)
                ax.plot(xs, -0.15 * xs, ls=':', color='#d9a400', lw=1.2)
                ax.axhline(s['mean_diff_cells'], color='black', ls='--', lw=1.2)
                ax.axhline(s['underestimation_cells'], color='#7b2cbf', ls='-.', lw=1)
                ax.axhline(s['overestimation_cells'], color='#8b1a1a', ls='-.', lw=1)
                ax.set_ylim(-y_cells, y_cells)
            else:
                for v, col in ((10, '#2a7f2a'), (-10, '#2a7f2a'), (15, '#d9a400'), (-15, '#d9a400')):
                    ax.axhline(v, ls=':', color=col, lw=1.2)
                ax.axhline(s['BA_bias_pct'], color='black', ls='--', lw=1.2)
                ax.axhline(s['BA_lower_pct'], color='#7b2cbf', ls='-.', lw=1)
                ax.axhline(s['BA_upper_pct'], color='#8b1a1a', ls='-.', lw=1)
                ax.set_ylim(-y_rel, y_rel)
            ax.axhline(0, color='0.6', lw=0.8, zorder=1)
            ax.set_xlim(0, x_max)
            ax.set_title(LABELS[name], fontsize=15, fontweight='bold', loc='left')
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=10)
            if r == n_rows - 1 or i + n_cols >= len(names):
                ax.set_xlabel('Average cell count of sample (predicted, manual)', fontsize=11)
            if c == 0:
                ax.set_ylabel('Difference (predicted - manual), cells' if kind == 'cells' else 'Difference (predicted - manual), % of manual', fontsize=11)
            side.axis('off')
            rows = panel_text(s, kind)
            top = 0.98
            side.text(0.0, top, 'Numbers', fontsize=12, fontweight='bold', va='top', transform=side.transAxes)
            for j, (k, v) in enumerate(rows):
                y0 = top - 0.075 - j * 0.058
                side.text(0.0, y0, k, fontsize=10.5, va='top', color='0.25', transform=side.transAxes)
                side.text(1.0, y0, v, fontsize=10.5, va='top', ha='right', fontweight='bold', transform=side.transAxes)
        handles = [Line2D([], [], marker='o', ls='', color=col, label=lab) for lab, col in REGIONS.values()]
        if kind == 'cells':
            handles += [Line2D([], [], color='black', ls='--', label='mean difference'), Line2D([], [], color='#7b2cbf', ls='-.', label='largest under-estimation'),
                        Line2D([], [], color='#8b1a1a', ls='-.', label='largest over-estimation')]
        else:
            handles += [Line2D([], [], color='black', ls='--', label='mean relative difference'), Line2D([], [], color='#7b2cbf', ls='-.', label='lower 95% limit'),
                        Line2D([], [], color='#8b1a1a', ls='-.', label='upper 95% limit')]
        handles += [Line2D([], [], color='#d9a400', ls=':', label='+-15% of manual count'), Line2D([], [], color='#2a7f2a', ls=':', label='+-10% of manual count')]
        fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(f'Bland-Altman, predicted vs manual count, external XGB_UNetFuse data ({args.count} detections), same axes in all panels', fontsize=14, y=0.995)
        fig.subplots_adjust(left=0.05, right=0.985, top=0.94, bottom=0.08)
        fig.savefig(OUT / f'bland_altman_{kind}.png', dpi=170)
        fig.savefig(OUT / f'bland_altman_{kind}.pdf')
        plt.close(fig)
    table = pd.DataFrame(stats).drop_duplicates(subset=['decoder'])
    table.to_csv(OUT / 'bland_altman_stats.csv', index=False)
    print(table.round(2).T.to_string())
    print('plots written to', OUT)


if __name__ == '__main__':
    main()
