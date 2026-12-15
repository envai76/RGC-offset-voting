# 5_merge_rules

Two additions for the P5 paper, no training involved.

## 1. Merge rules (`01_merge_rules.ipynb`, `merge_rules.py`)
Question: does a merge radius that follows the predicted local cell spacing at each peak (TIER1) help for cells that really lie close together, and what does it cost in additional detections?

Fixed network: method 08, EMA weights of fine-tuning epoch 40. Same TIER1 structure for all rules (four-flip averaging, mask-weighted votes, local vote threshold); only the merge radius differs:

| rule | radius |
|---|---|
| `fixed` | one radius for every peak and frame (the radius is tuned, 6 to 18 px) |
| `frame` | merge factor x median predicted spacing of the frame |
| `peak` | merge factor x predicted spacing at each peak (TIER1) |

Protocol: each rule is tuned separately on the four tuning animals (15, 20, 23, 47; 96 frames) with the same grid (mask threshold, vote threshold, minimum peak distance, radius or merge factor) and the same selection rule (F2); then applied unchanged to RGC-Structured-2 (264 frames, 11 animals). Same ruler as everywhere (strict 25 px, rescue 45 px, interior-only extra detections, border 35 px), animal-level bootstrap (5,000 resamples, seed 0).

Close-pair analysis (test set): pairs of annotated cells closer than 15, 20, 25 and 36 px; for each rule the number of pairs with both cells found separately, with one cell found (merged or lost) and with none; the cost as extra interior detections, split into those next to an annotated cell (within 30 px) and isolated ones, and those near a close pair. Differences against the `peak` rule with animal-level intervals.

Outputs in `artifacts/`: `tuned_rules.json`, `tuning_grid_<rule>.csv`, `structured2_per_image_rules.csv` (with annotated and predicted centroids), `structured2_pooled.csv`, `structured2_values_with_ci.csv`, `structured2_differences_vs_peak.csv`, `close_pairs_summary.csv`, `close_pairs_differences_vs_peak.csv`, `extras_by_type.csv`, `close_pairs_by_region_25px.csv`, `per_image_close_pairs.csv`, `summary.txt`, `fig_merge_rules.png`.

Run: GPU needed for the tuning and the decoding of the test frames (about 1.5 hours); the analysis reads saved results. Smoke test: `python merge_rules.py gpu --limit 1 --cpu` (writes to `artifacts_smoke`).

## 2. Count agreement (`02_count_agreement.ipynb`, `agreement.py`)
Bland-Altman bias and 95% limits of agreement of the per-frame count, the pooled count error in cells, and the cell-by-cell errors (missed + extra) next to it, for OLD, TIER1, refined TIER1 and Cellpose-SAM (zero-shot F2-tuned, fine-tuned). Predicted count = detections minus the detections near the frame border; reference = the annotated dots (after the audit of the laboratory spreadsheets). Reads saved per-image results only.
