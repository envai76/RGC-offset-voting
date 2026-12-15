# RGC-Structured-2 results package

Ruler for all decoders: strict 25 px, rescue 45 px, border 35 px.

## Table 1. The three decoders
File: `tables/Table_01_decoders.png` (and `Table_01_decoders.csv`)

All three use the same trained network (EMA, epoch 40) and the same images; they differ only in the read-out step that turns the network output into cell positions. Their settings were tuned only on held-out RGC-Structured animals. RGC-Structured-2 was never used for training or tuning.

## Table 2. The RGC-Structured-2 images
File: `tables/Table_02_dataset.png` (and `Table_02_dataset.csv`)

Images used for every number in this package. "Annotated cells" are the human dots of the marked-up images (the ground truth).

## Figure 1. How to read the review images
File: `figures/Figure_01_legend.png`

Marks used in the review images. A prediction is matched to a human annotation if it is within 25 px (strict); unmatched ones get a second chance within 45 px (rescued). Unmatched predictions within 35 px of the image edge are not counted as errors. Both match types count as correct detections.

## Figure 2. Same region of the same image: annotations, OLD, TIER1, REFINED TIER1
File: `figures/Figure_02_examples.png`

Each row is one image, each window is 360 x 360 px. Windows were chosen automatically where TIER1 recovered the most cells that OLD missed, so they show where the versions differ most; they are not typical windows. The full images are in the review_images folder.

## Table 3. Headline results, pooled over all images
File: `tables/Table_03_headline.png` (and `Table_03_headline.csv`)

Ruler: strict 25 px, rescue 45 px, border 35 px. TP = correct detections (strict + rescued). FN = annotated cells with no detection. FP interior = unmatched predictions away from the edge. FP border = unmatched predictions near the edge (not counted as errors). Precision = TP / (TP + FP interior); recall = TP / (TP + FN).

## Table 4. Results by region, pooled over the images of each region
File: `tables/Table_04_by_region.png` (and `Table_04_by_region.csv`)

Same definitions as the previous results table, computed separately for Central, Middle and Peripheral images.

## Figure 3. Overview: misses, extra detections and total count
File: `figures/Figure_03_overview.png`

(a)-(d): mean per image (bars) with 95% confidence intervals from resampling the animals. (e) Paired change versus OLD per image, with 95% CI; left of zero = fewer, right of zero = more. (f) Share of images in which TIER1 misses fewer cells than OLD, and in which the cells recovered are at least as many as the extra interior detections added.

## Figure 4. Total count versus the annotation total: Bland-Altman by region (border predictions removed)
File: `figures/Figure_04_ba_border.png`

One point per image: x = mean of annotation count and prediction count, y = (prediction - annotation) / annotation in %. Black line = bias, red dashed lines = 95% limits of agreement. Predictions near the image edge are removed from the count, as the ruler does not treat them as errors.

## Figure 5. Total count versus the annotation total: Bland-Altman by region (all predictions)
File: `figures/Figure_05_ba_all.png`

Same plot counting every prediction, including those near the image edge.

## Table 5. Count agreement statistics
File: `tables/Table_05_count_agreement.png` (and `Table_05_count_agreement.csv`)

Bias = mean difference in % of the annotation count; SD = its standard deviation; LoA = bias +/- 1.96 SD; MAE in cells per image; MAPE in %.

## Figure 6. Missed cells per image
File: `figures/Figure_06_fn_dist.png`

Top: box plots (box = middle half of the images, line = median, triangle = mean). Bottom: cumulative distribution; a curve that is higher and further left means more images with few misses. Values are counts of cells per image, not percentages.

## Figure 7. Extra interior detections per image
File: `figures/Figure_07_fp_dist.png`

Same layout as the missed-cells figure, for predictions with no annotation nearby and away from the image edge. Counts per image.

## Figure 8. Unmatched predictions near the image edge (not counted as errors)
File: `figures/Figure_08_border_dist.png`

Same layout, for unmatched predictions within the border margin. These are shown for completeness; the ruler does not penalize them.

## Figure 9. The trade-off, image by image
File: `figures/Figure_09_tradeoff.png`

Each point is one image. x = change in missed cells, y = change in extra interior detections (B minus A). Below the dashed diagonal, more cells were recovered than extra detections were added. Corner boxes count the images in each quadrant; a little jitter is added so overlapping points stay visible.

## Table 6. Average per image, by region
File: `tables/Table_06_average_per_image.png` (and `Table_06_average_per_image.csv`)

Mean per image. In parentheses: change relative to OLD (cells per image).

## Figure 10. Average change per image compared with OLD
File: `figures/Figure_10_average_change.png`

Mean change per image in cells, by region, for TIER1 and REFINED TIER1.

## Figure 11. Consistency across the 11 animals
File: `figures/Figure_11_per_animal.png`

Each animal separately. (a)-(b): average change per image versus OLD. (c): total count versus the annotation total (%, border predictions removed) for OLD and TIER1; the lines show the shift from OLD to TIER1 in each animal.

## Table 7. Per-animal results
File: `tables/Table_07_per_animal.png` (and `Table_07_per_animal.csv`)

Per image averages for each animal; total count = prediction total versus annotation total in %, border predictions removed.

## Table 8. Scoreboard: every change in real units with 95% confidence intervals
File: `tables/Table_08_scoreboard.png` (and `Table_08_scoreboard.csv`)

Differences are B - A with a 95% CI from resampling the animals. A verdict is "better"/"worse" only if the interval excludes 0; "(tiny)" = under 0.5 cells per image or 0.25 percentage points. Errors are shown instead of recall/precision because percentages near 100% hide real improvements. The last measure is signed: "higher" = counts more cells.

## Figure 12. Where the detections of TIER1 come from
File: `figures/Figure_12_provenance.png`

(a) TIER1 detections split by whether OLD also has one within 12 px. (b) Overlap of the interior extras of TIER1 and REFINED TIER1. (c) Brightness at each kind of point (mean of a 9 x 9 window, divided by the 99th percentile of the image).

## Table 9. Where the detections of TIER1 come from: numbers
File: `tables/Table_09_provenance.png` (and `Table_09_provenance.csv`)

Numbers behind the previous figure. "New" = no OLD detection within 12 px.
