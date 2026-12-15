"""Does training with the scale head help localisation when the decoder is the SAME fixed one for both networks?

Both networks (`full` = trained with the scale head, `no_scale` = scale head not trained) are decoded with exactly the same decoder:
the frozen TIER1 settings with a constant spacing of 48 px, i.e. one fixed merge radius (0.3 x 48 = 14.4 px) for every peak. The decoder cannot
use the scale head, so any difference comes from what the network learned. Seeds 17 and 101 (seed 102 is added when it has been trained).

Inputs (already produced):
  no_scale seed 17 : 4_ablation_and_external/artifacts/variants_eval/structured2_per_image_no_scale.csv   (this exact decoder)
  no_scale seed 101: 4_ablation_and_external/artifacts/seed_repeats/structured2_per_image_no_scale_seed101.csv (this exact decoder)
New runs (GPU, about 10 minutes each): `full` of each seed decoded with the same constant-spacing decoder.

Output: artifacts_same_decoder/  per_image_full_fixedradius_seed<N>.csv, by_region_and_seed.csv, summary.txt
Difference convention: cells = (network without the scale head) minus (network with it) for missed cells; extra detections the same way,
so a positive missed difference means the scale head helps. Animal-level 95% bootstrap (5,000 resamples, seed 0), same animals for both.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '4_ablation_and_external'))
import rgc_data as D                                        # noqa: E402
import rgc_decode as RD                                     # noqa: E402
import rgc_eval as E                                        # noqa: E402
import baseline_common as bc                                # noqa: E402
from variants import CONSTANT_SPACING_PX                    # noqa: E402

V5 = HERE.parent / '4_ablation_and_external' / 'artifacts'
OUT = HERE / 'artifacts_same_decoder'
SEEDS = {
    17: {'full_ckpt': V5 / 'training' / 'full' / 'latest.pth',
         'no_scale_csv': V5 / 'variants_eval' / 'structured2_per_image_no_scale.csv'},
    101: {'full_ckpt': V5 / 'training_seeds' / 'seed101' / 'full' / 'latest.pth',
          'no_scale_csv': V5 / 'seed_repeats' / 'structured2_per_image_no_scale_seed101.csv'},
    102: {'full_ckpt': V5 / 'training_seeds' / 'seed102' / 'full' / 'latest.pth',
          'no_scale_csv': V5 / 'seed_repeats' / 'structured2_per_image_no_scale_seed102.csv'},
}
N_BOOT = 5000


def read(path):
    return pd.read_csv(path, dtype={'animal_id': str})


def run_full_with_fixed_decoder(seed, info, device, tier1):
    csv = OUT / f'per_image_full_fixedradius_seed{seed}.csv'
    if csv.exists():
        return read(csv)
    done = info['full_ckpt'].parent / 'done.json'
    if seed != 17 and not done.exists():
        print(f'seed {seed}: full not trained yet, skipped')
        return None
    import rgc_model as M
    net, payload = M.load_checkpoint_model(info['full_ckpt'], device)
    assert payload['epoch'] == payload['epochs'], f'seed {seed} full is not finished'
    cfg = tier1.but(constant_spacing=CONSTANT_SPACING_PX)       # exactly the decoder of the no_scale evaluation
    df = E.run_configs(E.test_manifest(), net, device, {f'full_fixedradius_seed{seed}': cfg}, desc=f'full seed {seed}, fixed radius')
    df.to_csv(csv, index=False)
    return df


def boot_difference(a, b, column, n_boot=N_BOOT, seed=0):
    """(sum over animals of b - a) with animal-level interval; a and b share the animals."""
    animals = sorted(set(a.animal_id) & set(b.animal_id))
    pa = a.groupby('animal_id')[column].sum().loc[animals].to_numpy(float)
    pb = b.groupby('animal_id')[column].sum().loc[animals].to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(animals), (n_boot, len(animals)))
    delta = (pb - pa)[draws].sum(axis=1)
    lo, hi = np.percentile(delta, [2.5, 97.5])
    return float((pb - pa).sum()), float(lo), float(hi)


def main():
    OUT.mkdir(exist_ok=True)
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tier1 = RD.config_from_record(json.load(open(D.ROOT / '2_decoder' / 'artifacts' / 'tier1_recall_oriented_decoder' / 'frozen_decoder.json')))
    rows, lines = [], []
    for seed, info in SEEDS.items():
        if not info['no_scale_csv'].exists():
            print(f'seed {seed}: no_scale evaluation not available, skipped')
            continue
        full = run_full_with_fixed_decoder(seed, info, device, tier1)
        if full is None:
            continue
        none = read(info['no_scale_csv'])
        for region in ['all', 'C', 'M', 'P']:
            f = full if region == 'all' else full[full.region == region]
            n = none if region == 'all' else none[none.region == region]
            f, n = f.sort_values('image_id'), n.sort_values('image_id')
            found, lo, hi = boot_difference(f, n, 'FN_missed')         # missed without minus missed with = cells the scale head finds
            extra, elo, ehi = boot_difference(f, n, 'FP_interior')     # extra without minus extra with (negative: scale-head net has more)
            rows.append({'seed': seed, 'region': region, 'missed_with_scale_head': int(f.FN_missed.sum()), 'missed_without': int(n.FN_missed.sum()),
                         'cells_found_by_scale_head': found, 'found_lo': lo, 'found_hi': hi,
                         'extra_with_scale_head': int(f.FP_interior.sum()), 'extra_without': int(n.FP_interior.sum()),
                         'extra_diff_without_minus_with': extra, 'extra_lo': elo, 'extra_hi': ehi,
                         'gt_cells': int(f.gt_count.sum())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'by_region_and_seed.csv', index=False)
    lines.append('Same fixed decoder for both networks (TIER1 settings, constant spacing 48 px => one 14.4 px merge radius).')
    lines.append('cells_found_by_scale_head = missed without - missed with (positive: the scale-head network finds more cells); animal-level 95% interval.')
    lines.append(table.round(1).to_string(index=False))
    # overall F1/F2 differences per seed (animal-level)
    for seed, info in SEEDS.items():
        p = OUT / f'per_image_full_fixedradius_seed{seed}.csv'
        if p.exists() and info['no_scale_csv'].exists():
            full, none = read(p), read(info['no_scale_csv'])
            values, diffs = E.paired_bootstrap({'with_scale_head': full.assign(decoder='x'), 'without': none.assign(decoder='x')}, reference='without')
            d = diffs[diffs.metric.isin(['recall', 'precision', 'F1', 'F2'])]
            lines += ['', f'seed {seed}: with scale head minus without (pp, animal-level 95%)', d[['metric', 'difference', 'lo', 'hi']].round(3).to_string(index=False)]
    (OUT / 'summary.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
