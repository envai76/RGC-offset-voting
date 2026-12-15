"""Evidence for: 'the dots differ from the manual counts in 500 of 893 frames (34 by more than five cells)'.
Reads artifacts/external_xgb_metrics/frames.csv (read-only), writes external_dots_vs_manual_counts.json."""
import json, pandas as pd
d = pd.read_csv('artifacts/external_xgb_metrics/frames.csv')
d = d[d.decoder == 'tier1'].drop_duplicates('image_id').dropna(subset=['dot_count'])   # 30 'eval' frames have no dot file
diff = d.dot_count - d.manual_count; a = diff.abs(); rel = 100 * a / d.manual_count
out = dict(frames=len(d), animals=int(d.animal_id.nunique()), dots=int(d.dot_count.sum()), manual=int(d.manual_count.sum()),
           differ=int((a > 0).sum()), d1_2=int(((a >= 1) & (a <= 2)).sum()), d3_5=int(((a >= 3) & (a <= 5)).sum()),
           gt5=int((a > 5).sum()), gt10=int((a > 10).sum()), maxabs=float(a.max()),
           dots_lt=int((diff < 0).sum()), dots_gt=int((diff > 0).sum()), net=int(diff.sum()),
           net_pct=float(100 * diff.sum() / d.manual_count.sum()), mean_abs_pct=float(rel.mean()),
           median_abs_pct=float(rel.median()), gt1pct=int((rel > 1).sum()), gt2pct=int((rel > 2).sum()), gt5pct=int((rel > 5).sum()),
           per_split={k: dict(n=len(g), differ=int(((g.dot_count - g.manual_count) != 0).sum())) for k, g in d.groupby('split')},
           top=[dict(image=r.image_id, animal=str(r.animal_id), manual=int(r.manual_count), dots=int(r.dot_count))
                for r in d.loc[a.sort_values(ascending=False).index[:8]].itertuples()])
json.dump(out, open('reviewer_evidence/external_dots_vs_manual_counts.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
