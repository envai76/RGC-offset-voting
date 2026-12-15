"""Review status of the additional detections of every method in the frames the expert has finished (CPU, seconds; reads files only, nothing is trained).

The reference and all earlier numbers stay as they are. Here only the additional (interior, unmatched) detections of each method are labelled:
  accepted  = lies within R px of a TIER1 candidate that the expert accepted
  rejected  = lies within R px of a TIER1 candidate that the expert rejected
  pending   = no decided TIER1 candidate within R px (still to be reviewed)
Main setting: R = 10 px, nearest decided INTERIOR candidate, and each decided candidate may label only ONE detection of a method (one-to-one, closest pairs first),
so that a split cell of a detector is not counted twice. Sensitivity: R = 5 / 10 / 15 px, with and without the one-to-one rule.

Run:   python review_status_table.py
Writes artifacts/review_status/: status_table.csv (main), status_by_region.csv, status_sensitivity.csv, self_check.txt, status_table.tex
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgc_eval as E                                  # noqa: E402,F401  (puts 3_baselines on the path)
import baseline_common as bc                          # noqa: E402

REVIEW_JS = HERE.parent / 'RGC_Structured_2' / 'expert_review' / 'review_data.js'
REVIEW_JSON = HERE.parent / 'RGC_Structured_2' / 'expert_review' / 'review_decisions.json'
OUT = HERE / 'artifacts' / 'review_status'
OUT.mkdir(parents=True, exist_ok=True)
MAIN_R = 10.0
RADII = (5.0, 10.0, 15.0)

METHODS = {   # label -> (per-image csv, value of the decoder column or None for "the only one")
    'OLD': (bc.OUR_RESULTS_CSV, 'old'),
    'TIER1': (bc.OUR_RESULTS_CSV, 'tier1'),         # the decoder of the paper (1,128 missed / 4,057 additional); NOT 'tier1_refined', an earlier variant
    'Centre heat map': (HERE / 'artifacts' / 'centre_heatmap_baseline' / 'test_per_image.csv', None),
    'Cellpose-SAM zero-shot (F2)': (bc.ARTIFACTS / 'cellpose_sam_zero_shot_v2' / 'cellpose_sam_zero_shot_structured2_per_image.csv', 'cellpose_sam_zs_F2'),
    'Cellpose-SAM fine-tuned': (bc.ARTIFACTS / 'cellpose_sam_finetuned_dots_v2' / 'cellpose_sam_finetuned_structured2_per_image.csv', 'cellpose_sam_ft_F2'),
}


def key(image_id, p):
    f = lambda v: str(int(v)) if float(v).is_integer() else str(v)
    return f'{image_id}|P{f(p[0])}_{f(p[1])}'


def label(pred, cand_xy, cand_dec, radius, one_to_one):
    """Return an array of 'a' / 'r' / 'p' for the detections `pred` (n,2) given the decided candidates."""
    out = np.array(['p'] * len(pred))
    if len(pred) == 0 or len(cand_xy) == 0:
        return out
    tree = cKDTree(cand_xy)
    if not one_to_one:
        d, j = tree.query(pred, k=1)
        ok = d <= radius
        out[ok] = cand_dec[j[ok]]
        return out
    pairs = []
    for i, p in enumerate(pred):
        for j in tree.query_ball_point(p, radius):
            pairs.append((float(np.hypot(*(cand_xy[j] - p))), i, j))
    used_p, used_c = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_p and j not in used_c:
            used_p.add(i); used_c.add(j); out[i] = cand_dec[j]
    return out


def main():
    data = json.loads(REVIEW_JS.read_text(encoding='utf-8').split('=', 1)[1].rstrip().rstrip(';'))
    images = {i['id']: i for i in data['images']}
    rev = json.loads(REVIEW_JSON.read_text(encoding='utf-8'))
    dec, visited = rev['decisions'], sorted(set(rev['visited']))

    cand = {}   # image -> (xy, decision) of the decided interior TIER1 candidates
    n_cand = n_dec = 0
    for iid in visited:
        xy, de = [], []
        for p in images[iid]['fp']:
            n_cand += 1
            d = dec.get(key(iid, p))
            if d in ('a', 'r'):
                n_dec += 1
                xy.append((float(p[0]), float(p[1]))); de.append(d)
        cand[iid] = (np.asarray(xy, float).reshape(-1, 2), np.asarray(de))

    rows, sens, per_region = [], [], []
    self_check = [f'frames finished by the expert: {len(visited)}; interior TIER1 candidates in them: {n_cand}; decided: {n_dec}']
    for method, (path, name) in METHODS.items():
        df = pd.read_csv(path)
        if name is None:
            names = df.decoder.unique()
            assert len(names) == 1, f'several decoders in {path}: {names}'
            name = names[0]
        df = df[df.decoder == name].set_index('image_id')
        extras = []   # (image, region, x, y)
        for iid in visited:
            row = df.loc[iid]
            gt = np.asarray(json.loads(row.gt_points_xy), np.float32).reshape(-1, 2)
            pred = np.asarray(json.loads(row.predicted_centroids_xy), np.float32).reshape(-1, 2)
            m = bc.match_refined(gt, pred, (images[iid]['h'], images[iid]['w']))
            for p in pred[m['interior_unmatched_pred']]:
                extras.append((iid, iid.split('-')[2], float(p[0]), float(p[1])))
        ex = pd.DataFrame(extras, columns=['image_id', 'region', 'x', 'y'])
        for radius in RADII:
            for o2o in (False, True):
                lab = np.empty(len(ex), dtype='<U1')
                for iid, g in ex.groupby('image_id'):
                    lab[g.index.values] = label(g[['x', 'y']].values, *cand[iid], radius, o2o)
                n = {k: int((lab == k).sum()) for k in 'arp'}
                sens.append({'method': method, 'radius_px': radius, 'one_to_one': o2o, 'additional': len(ex), 'accepted': n['a'], 'rejected': n['r'], 'pending': n['p']})
                if radius == MAIN_R and o2o:
                    rows.append({'method': method, 'additional': len(ex), 'accepted': n['a'], 'rejected': n['r'], 'pending': n['p'],
                                 'accepted_pct_of_all': 100 * n['a'] / len(ex), 'rejected_pct_of_all': 100 * n['r'] / len(ex), 'pending_pct_of_all': 100 * n['p'] / len(ex),
                                 'accepted_pct_of_decided': 100 * n['a'] / max(n['a'] + n['r'], 1)})
                    for reg in ('C', 'M', 'P'):
                        k = (ex.region == reg).values
                        per_region.append({'method': method, 'region': reg, 'additional': int(k.sum()), 'accepted': int((lab[k] == 'a').sum()),
                                           'rejected': int((lab[k] == 'r').sum()), 'pending': int((lab[k] == 'p').sum())})
                    if method == 'TIER1':
                        # how well does the current TIER1 agree with the candidate list the expert saw?
                        tot = sum(len(cand[i][0]) for i in visited)
                        covered = 0
                        for iid in visited:
                            xy = cand[iid][0]
                            e = ex[ex.image_id == iid][['x', 'y']].values
                            if len(xy) and len(e):
                                covered += int((cKDTree(e).query(xy)[0] <= MAIN_R).sum())
                        self_check += [f'TIER1 additional detections now in these frames: {len(ex)}; decided candidates {tot}; decided candidates that have a current TIER1 '
                                       f'additional detection within {MAIN_R:.0f} px: {covered}; current TIER1 detections without a decided candidate: {n["p"]}',
                                       'a small difference is expected only if the review list was made with a slightly different TIER1 run']
    status = pd.DataFrame(rows)
    status.round(2).to_csv(OUT / 'status_table.csv', index=False)
    pd.DataFrame(per_region).to_csv(OUT / 'status_by_region.csv', index=False)
    pd.DataFrame(sens).to_csv(OUT / 'status_sensitivity.csv', index=False)
    (OUT / 'self_check.txt').write_text('\n'.join(self_check), encoding='utf-8')

    tex = ['\\begin{tabular}{lrrrr}', '\\toprule', 'Method & Additional & Accepted & Rejected & To review \\\\', '\\midrule']
    num = lambda n: f'{n:,}'.replace(',', '{,}')
    for r in rows:
        cell = lambda n, p: f'{num(n)} ({p:.1f}\\%)'
        tex.append(f"{r['method']} & {num(r['additional'])} & {cell(r['accepted'], r['accepted_pct_of_all'])} & "
                   f"{cell(r['rejected'], r['rejected_pct_of_all'])} & {cell(r['pending'], r['pending_pct_of_all'])} \\\\")
    tex += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'status_table.tex').write_text('\n'.join(tex), encoding='utf-8')

    pd.set_option('display.width', 220)
    print('\n'.join(self_check))
    print('\nMAIN (R = 10 px, one-to-one):')
    print(status.round(1).to_string(index=False))
    print('\nBY REGION (main setting):')
    print(pd.DataFrame(per_region).to_string(index=False))
    print('\nSENSITIVITY (accepted / rejected / pending):')
    print(pd.DataFrame(sens).to_string(index=False))
    print('written to', OUT)


if __name__ == '__main__':
    main()
