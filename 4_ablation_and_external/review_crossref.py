"""Expert review (the expert, TIER1 candidates) put together with everything else we have. Reads files only; no network is run.

1. Checks the counts of the review file (accepted / rejected candidates, per animal).
2. Looks up the expert's decisions for the detections that differ with and without the scale head (artifacts/review_scale).
3. For the frames she has already finished, lists what the OTHER methods add that she has not seen yet (blind list for the same protocol).

Inputs (paths below): review_data.js (candidates), review_decisions.json (decisions, keys 'image|P<x>_<y>' = interior candidate, 'image|B<x>_<y>' = border candidate;
'a' = accepted as a real cell, 'r' = rejected).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_eval as E                                  # noqa: E402  (puts 3_baselines on the path)
import baseline_common as bc                          # noqa: E402

REVIEW_JS = HERE.parent / 'RGC_Structured_2' / 'expert_review' / 'review_data.js'
REVIEW_JSON = HERE.parent / 'RGC_Structured_2' / 'expert_review' / 'review_decisions.json'
SAME_SPOT_PX = 10.0
OUT = HERE / 'artifacts' / 'review_crossref'
OUT.mkdir(parents=True, exist_ok=True)

METHOD_FILES = {   # method -> (per-image csv, value of the `decoder` column)
    'OLD': (bc.OUR_RESULTS_CSV, 'old'),
    'TIER1': (bc.OUR_RESULTS_CSV, 'tier1'),
    'Cellpose-SAM zero-shot F2-tuned': (bc.ARTIFACTS / 'cellpose_sam_zero_shot_v2' / 'cellpose_sam_zero_shot_structured2_per_image.csv', 'cellpose_sam_zs_F2'),
    'Cellpose-SAM zero-shot F1-tuned': (bc.ARTIFACTS / 'cellpose_sam_zero_shot_v2' / 'cellpose_sam_zero_shot_structured2_per_image.csv', 'cellpose_sam_zs_F1'),
    'Cellpose-SAM fine-tuned': (bc.ARTIFACTS / 'cellpose_sam_finetuned_dots_v2' / 'cellpose_sam_finetuned_structured2_per_image.csv', 'cellpose_sam_ft_F2'),
}


def load_review():
    data = json.loads(REVIEW_JS.read_text(encoding='utf-8').split('=', 1)[1].rstrip().rstrip(';'))
    images = {i['id']: i for i in data['images']}
    review = json.loads(REVIEW_JSON.read_text(encoding='utf-8'))
    return images, review['decisions'], set(review['visited']), review


def point_key(prefix, image_id, p):
    f = lambda v: str(int(v)) if float(v).is_integer() else str(v)
    return f'{image_id}|{prefix}{f(p[0])}_{f(p[1])}'


def decided_points(images, decisions, visited):
    """DataFrame of every decided TIER1 candidate: image_id, x, y, kind (interior/border), decision (a/r)."""
    rows = []
    for iid in sorted(visited):
        for kind, prefix, pts in (('interior', 'P', images[iid]['fp']), ('border', 'B', images[iid]['border_pts'])):
            for p in pts:
                rows.append({'image_id': iid, 'x': float(p[0]), 'y': float(p[1]), 'kind': kind, 'decision': decisions.get(point_key(prefix, iid, p))})
    return pd.DataFrame(rows)


def lookup(decided_by_image, image_id, x, y):
    d = decided_by_image.get(image_id)
    if d is None or len(d) == 0:
        return None
    dist = np.hypot(d.x.values - x, d.y.values - y)
    j = int(np.argmin(dist))
    return d.decision.values[j] if dist[j] <= SAME_SPOT_PX and d.decision.values[j] in ('a', 'r') else None


def main():
    images, decisions, visited, review = load_review()
    lines = [f'review file saved at {review["server_saved_at"]}, reviewer {review["annotator"]}, dataset {review["dataset_id"]}']
    decided = decided_points(images, decisions, visited)
    interior, border = decided[decided.kind == 'interior'], decided[decided.kind == 'border']
    lines += [f'frames finished: {len(visited)} of {len(images)} ({100 * len(visited) / len(images):.1f}%)',
              f'interior candidates decided: {interior.decision.isin(["a", "r"]).sum()} of {sum(len(i["fp"]) for i in images.values())} '
              f'(accepted {int((interior.decision == "a").sum())}, rejected {int((interior.decision == "r").sum())}, '
              f'undecided {int(interior.decision.isna().sum())})',
              f'border candidates decided: {border.decision.isin(["a", "r"]).sum()} (accepted {int((border.decision == "a").sum())}, rejected {int((border.decision == "r").sum())})']
    interior = interior.assign(animal=interior.image_id.str.split('-').str[0])
    per_animal = interior.groupby('animal').decision.value_counts().unstack(fill_value=0)
    per_animal['accept_%'] = 100 * per_animal['a'] / (per_animal['a'] + per_animal['r'])
    per_animal.to_csv(OUT / 'accept_rate_per_animal.csv')
    lines += ['', 'accepted share of the interior candidates, per animal:', per_animal.round(1).to_string()]

    by_image = {iid: g.reset_index(drop=True) for iid, g in decided.groupby('image_id')}

    # ---- 2. the detections that differ with / without the scale head
    key = pd.read_csv(HERE / 'artifacts' / 'review_scale' / 'review_extras_key.csv')
    blind = pd.read_csv(HERE / 'artifacts' / 'review_scale' / 'review_extras_blind.csv', dtype={'animal_id': str}).merge(key, on='item_id')
    blind['decision'] = [lookup(by_image, r.image_id, r.x, r.y) if r.image_id in visited else None for r in blind.itertuples()]
    blind['in_reviewed_frame'] = blind.image_id.isin(visited)
    blind.to_csv(OUT / 'scale_items_with_decisions.csv', index=False)
    lines += ['', 'detections that differ with (full) and without (no_scale) the scale head, against the decisions already made (match within '
              f'{SAME_SPOT_PX:.0f} px of a TIER1 candidate):']
    for net, g in blind.groupby('network'):
        inside = g[g.in_reviewed_frame]
        dec = inside.decision.value_counts()
        lines.append(f'  only in {net}: {len(g)} in all frames; {len(inside)} lie in the finished frames; of those {int(dec.get("a", 0))} accepted, '
                     f'{int(dec.get("r", 0))} rejected, {int(inside.decision.isna().sum())} have no decision yet (no TIER1 candidate at that spot)')

    # ---- 3. what the other methods add in the finished frames and she has not seen
    new_rows, coverage = [], []
    for method, (path, name) in METHOD_FILES.items():
        df = pd.read_csv(path)
        df = df[df.decoder == name].set_index('image_id')
        n_all = n_acc = n_rej = n_new = 0
        for iid in sorted(visited):
            row = df.loc[iid]
            gt = np.asarray(json.loads(row.gt_points_xy), np.float32).reshape(-1, 2)
            pred = np.asarray(json.loads(row.predicted_centroids_xy), np.float32).reshape(-1, 2)
            shape = (images[iid]['h'], images[iid]['w'])
            m = bc.match_refined(gt, pred, shape)
            for p in pred[m['interior_unmatched_pred']]:
                n_all += 1
                d = lookup(by_image, iid, float(p[0]), float(p[1]))
                if d == 'a':
                    n_acc += 1
                elif d == 'r':
                    n_rej += 1
                else:
                    n_new += 1
                    new_rows.append({'image_id': iid, 'animal_id': iid.split('-')[0], 'region': iid.split('-')[2], 'x': float(p[0]), 'y': float(p[1]), 'method': method})
        coverage.append({'method': method, 'interior_additional_in_finished_frames': n_all, 'already_accepted': n_acc, 'already_rejected': n_rej, 'not_yet_seen': n_new})
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(OUT / 'coverage_other_methods.csv', index=False)
    lines += ['', 'interior additional detections of the other methods in the finished frames, and how many already have a decision:', coverage.to_string(index=False)]

    new = pd.DataFrame(new_rows)
    if len(new):
        # one item per spot: merge detections of different methods that are within 10 px of each other
        items = []
        for iid, g in new.groupby('image_id'):
            g = g.sort_values(['x', 'y']).reset_index(drop=True)
            used = np.zeros(len(g), bool)
            for i in range(len(g)):
                if used[i]:
                    continue
                near = (np.hypot(g.x - g.x[i], g.y - g.y[i]) <= SAME_SPOT_PX) & ~used
                used |= near.values
                grp = g[near]
                items.append({'image_id': iid, 'animal_id': g.animal_id[i], 'region': g.region[i], 'x': float(grp.x.mean()), 'y': float(grp.y.mean()),
                              'methods': ' + '.join(sorted(grp.method.unique()))})
        items = pd.DataFrame(items).sample(frac=1.0, random_state=0).reset_index(drop=True)
        items.insert(0, 'item_id', [f'U{i + 1:05d}' for i in range(len(items))])
        items.drop(columns=['methods']).to_csv(OUT / 'review_union_blind.csv', index=False)
        items[['item_id', 'methods']].to_csv(OUT / 'review_union_key.csv', index=False)
        lines += ['', f'blind list for the finished frames: {len(items)} spots not yet seen (review_union_blind.csv; the key stays with us)']
    (OUT / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
