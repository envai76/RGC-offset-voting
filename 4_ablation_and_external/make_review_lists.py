"""Lists for the expert (Michelle) about the scale head: which detections differ between the network WITH the scale head (`full`) and the
network WITHOUT it (`no_scale`), on RGC-Structured-2 (same ruler: strict 25 px, rescue 45 px, interior-only extras, border 35 px).

Writes to artifacts/review_scale/:
  review_extras_blind.csv  detections that have no ground-truth dot, present in only one of the two networks (shuffled, no method name)
  review_extras_key.csv    the key: item_id -> which network produced it (do NOT show to the expert before the review is finished)
  gt_difference.csv        ground-truth dots found by only one of the two networks (the 'missed cell' side; the dot is already annotated)
  summary.txt              the counts

Only reads the saved per-image CSVs; no network is run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_eval as E                      # noqa: E402  (also puts 3_baselines on the path)
import baseline_common as bc              # noqa: E402

REF_A, REF_B = 'full', 'no_scale'         # A = with the scale head, B = without it
SAME_SPOT_PX = 10.0                       # two extra detections closer than this are 'the same detection'
OUT = HERE / 'artifacts' / 'review_scale'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0


def load(name):
    return pd.read_csv(HERE / 'artifacts' / 'variants_eval' / f'structured2_per_image_{name}.csv').set_index('image_id')


def image_shapes():
    manifest = bc.manifest_structured2()
    shapes = {}
    for row in manifest.itertuples(index=False):
        w, h = Image.open(row.raw_path).size
        shapes[row.image_id] = (h, w)
    return shapes


def analyse(row, shape):
    gt = np.asarray(json.loads(row.gt_points_xy), np.float32).reshape(-1, 2)
    pred = np.asarray(json.loads(row.predicted_centroids_xy), np.float32).reshape(-1, 2)
    m = bc.match_refined(gt, pred, shape)
    found = np.ones(len(gt), bool)
    found[m['unmatched_gt']] = False
    extras = pred[m['interior_unmatched_pred']]
    return gt, found, extras


def main():
    a, b = load(REF_A), load(REF_B)
    shapes = image_shapes()
    assert set(a.index) == set(b.index), 'the two networks were not evaluated on the same images'
    extras_rows, gt_rows = [], []
    totals = dict(extras_a_only=0, extras_b_only=0, extras_common=0, gt_found_only_a=0, gt_found_only_b=0)
    for image_id in sorted(a.index):
        ra, rb = a.loc[image_id], b.loc[image_id]
        shape = shapes[image_id]
        gt_a, found_a, ex_a = analyse(ra, shape)
        gt_b, found_b, ex_b = analyse(rb, shape)
        assert np.allclose(gt_a, gt_b), 'ground truth differs between the two files'
        meta = dict(image_id=image_id, animal_id=ra.animal_id, region=ra.region)

        # ground-truth dots found by only one network
        for i in np.where(found_a & ~found_b)[0]:
            gt_rows.append({**meta, 'x': float(gt_a[i, 0]), 'y': float(gt_a[i, 1]), 'found_by': REF_A}); totals['gt_found_only_a'] += 1
        for i in np.where(found_b & ~found_a)[0]:
            gt_rows.append({**meta, 'x': float(gt_a[i, 0]), 'y': float(gt_a[i, 1]), 'found_by': REF_B}); totals['gt_found_only_b'] += 1

        # interior extra detections present in only one network
        def near_any(point, others):
            return len(others) > 0 and np.min(np.linalg.norm(others - point, axis=1)) <= SAME_SPOT_PX
        for p in ex_a:
            if near_any(p, ex_b):
                totals['extras_common'] += 1
            else:
                extras_rows.append({**meta, 'x': float(p[0]), 'y': float(p[1]), 'network': REF_A}); totals['extras_a_only'] += 1
        for p in ex_b:
            if not near_any(p, ex_a):
                extras_rows.append({**meta, 'x': float(p[0]), 'y': float(p[1]), 'network': REF_B}); totals['extras_b_only'] += 1

    extras = pd.DataFrame(extras_rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    extras.insert(0, 'item_id', [f'S{i + 1:05d}' for i in range(len(extras))])
    extras[['item_id', 'network']].to_csv(OUT / 'review_extras_key.csv', index=False)
    extras.drop(columns=['network']).to_csv(OUT / 'review_extras_blind.csv', index=False)
    pd.DataFrame(gt_rows).to_csv(OUT / 'gt_difference.csv', index=False)

    lines = [
        f'with the scale head = {REF_A}, without = {REF_B}; RGC-Structured-2, {len(a)} images',
        f'pooled missed:  {REF_A} {int(a.FN_missed.sum())}   {REF_B} {int(b.FN_missed.sum())}   (difference {int(b.FN_missed.sum() - a.FN_missed.sum())} cells)',
        f'pooled extra interior: {REF_A} {int(a.FP_interior.sum())}   {REF_B} {int(b.FP_interior.sum())}   (difference {int(a.FP_interior.sum() - b.FP_interior.sum())} detections)',
        '',
        f'ground-truth dots found only with the scale head:    {totals["gt_found_only_a"]}',
        f'ground-truth dots found only without the scale head: {totals["gt_found_only_b"]}',
        f'   net: {totals["gt_found_only_a"] - totals["gt_found_only_b"]}  (should equal the missed-cell difference above)',
        '',
        f'extra interior detections only with the scale head:    {totals["extras_a_only"]}',
        f'extra interior detections only without the scale head: {totals["extras_b_only"]}',
        f'extra interior detections present in both:             {totals["extras_common"]}  (not in the review list)',
        f'   net: {totals["extras_a_only"] - totals["extras_b_only"]}  (close to, but not exactly, the pooled difference, because of the 10 px grouping)',
        f'items in review_extras_blind.csv: {len(extras)}',
    ]
    (OUT / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
