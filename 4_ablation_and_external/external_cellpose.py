"""Cellpose-SAM on the external XGB_UNetFuse images: zero-shot and fine-tuned on dots, with the settings already frozen on RGC-Structured (no re-tuning).

  cp_zeroshot  : published weights `cpsam`, flow threshold 0.8, cell-probability threshold 0.0   (F2-tuned on the four tuning animals)
  cp_finetuned : our dot-fine-tuned weights `cpsam_dots_r12` (trained on RGC-Structured only), flow 0.0, cell-probability -1.0 (F2-tuned)
Both settings are read from 3_baselines/artifacts/*_v2/frozen_settings.json. Cells are the centroids of the predicted masks, scored with the same
ruler as everything else (strict 25 px, rescue 45 px, border 35 px). The red channel is used, the six rotated frames are handled as in external_dataset_eval.py.

Run (from the folder 4_ablation_and_external, environment torch_env, nothing else on the GPU; about 20 to 30 minutes per model; resumable):
    python external_cellpose.py                       # both models
    python external_cellpose.py --models cp_zeroshot  # one model
    python external_cellpose.py --limit 20            # quick test
Output: artifacts/external_xgb_metrics/frames_cellpose.csv ; then run `python external_metrics.py --summary_only` to get the metrics tables
(it reads frames.csv and frames_cellpose.csv) and `python external_bland_altman.py` for the plots.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import external_dataset_eval as X             # noqa: E402

bc = X.bc
BASE = HERE.parent / '3_baselines'
sys.path.insert(0, str(BASE))
import cellpose_helpers as ch                 # noqa: E402

OUT = HERE / 'artifacts' / 'external_xgb_metrics'
ZS = json.load(open(BASE / 'artifacts' / 'cellpose_sam_zero_shot_v2' / 'frozen_settings.json'))
FT = json.load(open(BASE / 'artifacts' / 'cellpose_sam_finetuned_dots_v2' / 'frozen_settings.json'))
MODELS = {'cp_zeroshot': (ZS['pretrained'], tuple(ZS['settings']['cellpose_sam_zs_F2'])),
          'cp_finetuned': (FT['weights'], tuple(FT['settings']['cellpose_sam_ft_F2']))}


def main(models, limit, root, animal_key):
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / 'frames_cellpose.csv'
    frames = pd.read_csv(csv, dtype={'animal_id': str}) if csv.exists() else pd.DataFrame()
    manifest = X.build_manifest(Path(root), animal_key)
    for name in models:
        weights, (flow_t, cp_t) = MODELS[name]
        done = set(frames[frames.decoder == name].image_id) if len(frames) else set()
        todo = [r for r in manifest.itertuples(index=False) if r.image_id not in done]
        if limit:
            todo = todo[:limit]
        print(f'{name}: weights {weights}, flow {flow_t}, cellprob {cp_t}; {len(done)} frames done, {len(todo)} to do')
        if not todo:
            continue
        model = ch.load_model(weights)
        new = []
        for n, r in enumerate(tqdm(todo, desc=name), 1):
            gt = bc.extract_dot_points(r.dots_path) if r.dots_path else None
            image = X.read_red(r.raw_path, gt)
            dP, cp = ch.run_network(model, image)
            pts = bc.mask_centroids(ch.to_masks(model, dP, cp, flow_t, cp_t))
            row = {'decoder': name, 'image_id': r.image_id, 'animal_id': r.animal_id, 'split': r.split, 'region': r.region,
                   'manual_count': r.manual_count, 'dot_count': len(gt) if gt is not None else np.nan, 'detections_all': len(pts)}
            if gt is not None:
                m = bc.match_refined(gt, pts, image.shape)
                row.update({'TP': len(m['strict_matches']) + len(m['rescue_matches']), 'FN': len(m['unmatched_gt']),
                            'FP_interior': len(m['interior_unmatched_pred']), 'FP_border_ignored': len(m['border_unmatched_pred'])})
            new.append(row)
            if n % 50 == 0 or n == len(todo):
                frames = pd.concat([frames, pd.DataFrame(new)], ignore_index=True)
                frames.to_csv(csv, index=False)
                new = []
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--root', default=str(X.DEFAULT_ROOT))
    ap.add_argument('--animal_key', default='numeric', choices=['numeric', 'full'])
    a = ap.parse_args()
    main(a.models, a.limit, a.root, a.animal_key)
