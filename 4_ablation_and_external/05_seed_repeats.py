"""How much of an ablation difference is just run-to-run variation?

The ablation of notebook 02/03 trained every variant ONCE (seed 17). This script repeats the two runs that matter for the scale-head
statement (`full` = with the scale head, `no_scale` = without) with two more seeds, and then evaluates all of them on RGC-Structured-2 with the
same frozen TIER1 decoder as notebook 03 (no re-tuning on anything).
A new seed changes (a) which training windows and augmentations are drawn and (b) the random start of the centroid head. Stage 1 is the same.

Run from the folder 4_ablation_and_external, nothing else may use the GPU:
    python 05_seed_repeats.py train        # 4 trainings, about 1.4 h each (resumes by itself after a crash; workers=0)
    python 05_seed_repeats.py evaluate     # about 10 minutes per network; writes artifacts/seed_repeats/
Either step can be stopped and started again: finished work is skipped.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SEEDS = [101, 102]                      # seed 17 is the run already evaluated in notebook 03
TRAIN_SEEDS = []                        # training is switched OFF (it crashed the machine); seed 101 (both) and seed 102 (full) are finished.
                                        # To train seed 102 no_scale later, set TRAIN_SEEDS = [102] (about 2.5 to 3 h, nothing else on the GPU).
VARIANTS_TO_REPEAT = ['full', 'no_scale']
EPOCHS = 15
WORKERS = 0                             # 0 workers: slower by a few percent, but no worker crash/hang on this machine
MAX_ATTEMPTS = 6
TRAIN_ROOT = HERE / 'artifacts' / 'training_seeds'
OUT = HERE / 'artifacts' / 'seed_repeats'


def run_dir(variant, seed):
    return TRAIN_ROOT / f'seed{seed}' / variant


def train_all():
    for seed in TRAIN_SEEDS:
        for variant in VARIANTS_TO_REPEAT:
            if (run_dir(variant, seed) / 'done.json').exists():
                print('already finished:', variant, 'seed', seed)
                continue
            for attempt in range(1, MAX_ATTEMPTS + 1):
                command = [sys.executable, '-u', 'train_variant.py', '--variant', variant, '--epochs', str(EPOCHS),
                           '--workers', str(WORKERS), '--seed', str(seed), '--out_root', str(TRAIN_ROOT / f'seed{seed}')]
                print('>>', ' '.join(command), '(attempt', attempt, ')', flush=True)
                process = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:          # shown live, also inside a notebook cell
                    print(line, end='', flush=True)
                code = process.wait()
                if code == 0:
                    break
                print('!! training stopped with exit code', code, '; it resumes from latest.pth', flush=True)
            else:
                raise RuntimeError(f'{variant} seed {seed} did not finish after {MAX_ATTEMPTS} attempts')


def evaluate_all():
    import numpy as np
    import pandas as pd
    import torch
    import rgc_data as D, rgc_model as M, rgc_decode as RD, rgc_eval as E
    import baseline_common as bc
    from variants import VARIANTS

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tier1 = RD.config_from_record(json.load(open(D.ROOT / '2_decoder' / 'artifacts' / 'tier1_recall_oriented_decoder' / 'frozen_decoder.json')))
    test = E.test_manifest()

    runs = {}          # (variant, seed) -> per-image DataFrame ; seed 17 comes from notebook 03
    for variant in VARIANTS_TO_REPEAT:
        runs[(variant, 17)] = pd.read_csv(HERE / 'artifacts' / 'variants_eval' / f'structured2_per_image_{variant}.csv', dtype={'animal_id': str})
        for seed in SEEDS:
            csv = OUT / f'structured2_per_image_{variant}_seed{seed}.csv'
            if csv.exists():
                runs[(variant, seed)] = pd.read_csv(csv, dtype={'animal_id': str})
                continue
            d = run_dir(variant, seed)
            if not (d / 'done.json').exists():
                print('not trained yet, skipped:', variant, 'seed', seed)
                continue
            net, payload = M.load_checkpoint_model(d / 'latest.pth', device)
            assert payload['epoch'] == payload['epochs'], f'{variant} seed {seed} has not finished training'
            cfg = tier1.but(**VARIANTS[variant]['decoder'])
            df = E.run_configs(test, net, device, {f'{variant}_seed{seed}': cfg}, desc=f'structured2 {variant} seed {seed}')
            df.to_csv(csv, index=False)
            runs[(variant, seed)] = df
            del net
            torch.cuda.empty_cache()

    rows = []
    for (variant, seed), df in sorted(runs.items()):
        p = bc.pooled(df)
        rows.append({'variant': variant, 'seed': seed, 'missed': int(df.FN_missed.sum()), 'extra_interior': int(df.FP_interior.sum()),
                     'extra_border': int(df.FP_border_ignored.sum()), 'recall': p['recall'], 'precision': p['precision'],
                     'F1': p['F1'], 'F2': p['F2'], 'count_bias_pct': p['count_bias_pct']})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'runs_pooled.csv', index=False)
    print(table.round(2).to_string(index=False))

    effect = []                         # the scale head, seed by seed: how many cells it finds / adds
    for seed in [17] + SEEDS:
        if ('full', seed) in runs and ('no_scale', seed) in runs:
            a = table[(table.variant == 'full') & (table.seed == seed)].iloc[0]
            b = table[(table.variant == 'no_scale') & (table.seed == seed)].iloc[0]
            effect.append({'seed': seed, 'cells_found_by_scale_head (missed without - missed with)': int(b.missed - a.missed),
                           'extra_interior_added_by_scale_head': int(a.extra_interior - b.extra_interior), 'F2_with_minus_without': a.F2 - b.F2,
                           'F1_with_minus_without': a.F1 - b.F1})
    effect = pd.DataFrame(effect)
    effect.to_csv(OUT / 'scale_head_effect_per_seed.csv', index=False)
    print('\nEffect of the scale head, one row per seed (same seed for the with/without pair):')
    print(effect.round(3).to_string(index=False))
    # spread of one variant over seeds = run-to-run variation to compare every ablation difference with
    spread = table.groupby('variant')[['missed', 'extra_interior', 'F1', 'F2']].agg(['min', 'max'])
    spread.to_csv(OUT / 'spread_over_seeds.csv')
    print('\nRange over seeds for each variant (run-to-run variation):')
    print(spread.round(2).to_string())


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'train':
        train_all()
    elif mode == 'evaluate':
        evaluate_all()
    else:
        print(__doc__)
