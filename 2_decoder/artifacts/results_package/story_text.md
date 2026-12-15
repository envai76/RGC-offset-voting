# RGC-Structured-2: from the total count to individual cells (story text)

All numbers: RGC-Structured-2, 264 images, 11 animals, 84,237 annotated cells (319 per image on average; Central 410, Middle 336, Peripheral 212). Ground truth = human dots of the marked-up images. Ruler: strict 25 px, rescue 45 px, border 35 px. RGC-Structured-2 was never used to train the network or tune the decoders.

---

## 1. Does the total count agree with the annotations? (OLD decoder)

[Figure A1: Bland-Altman, three regions in one plot, all predictions - `story_BA_three_decoders_all_predictions.png`, OLD panel]

We first ask the simplest question: for each image, how close is the number of predicted cells to the number of annotated cells? Each point in the plot is one image. The vertical axis is the difference in percent, (prediction - annotation) / annotation. The black line is the average difference (the bias) and the dashed lines are the 95% limits, between which 95% of the images fall.

OLD counts slightly too many cells: the bias is +3.15% (median +2.37%), and 95% of the images are between -7.2% and +13.5%. In cells, the average absolute error is 14.5 cells per image (MAPE 4.5%). The error depends on region: Central has the largest spread (bias +3.6%, MAPE 5.9%, 23.4 cells per image), Middle is in between (+3.1%, 4.1%, 13.4 cells), and Peripheral is the smallest (+2.7%, 3.5%, 6.5 cells). Central images simply contain more cells (about 410 per image against 212 in Peripheral), so the same percentage error means more cells.

## 2. Part of this overcount comes from the image edge

[Figure A2: same plot with border predictions removed - `story_BA_three_decoders_border_removed.png`, OLD panel]

Cells cut off at the image edge are usually not annotated, but the network still detects them. If we remove the predictions within 35 px of the edge, the bias of OLD drops from +3.15% to -0.11%. The mean absolute error drops from 14.5 to 11.1 cells per image (MAPE 3.2%). Per region the bias is +0.6% (Central), -0.1% (Middle) and -0.8% (Peripheral). So on the total count, OLD is almost unbiased. This is what it was tuned for.

## 3. A good total can hide many individual errors

[Table 3 and Figure 3, panels (a)-(b), OLD bars]

The total count does not tell us whether the right cells were found. A missed cell (FN) and an extra detection (FP) cancel in the total. For OLD, 3,010 annotated cells are not detected (3.6% of all annotations, 11.4 per image) and 2,825 interior predictions have no annotation nearby (10.7 per image). The two almost cancel, 185 cells apart over 84,237, which is why the total looks so good. In terms of detection quality, OLD finds 96.4% of the annotated cells (recall) and 96.6% of its interior predictions are correct (precision).

## 4. The misses are concentrated in the dense central region

[Table 4 / Table 6, Figure 6]

Missed cells per image: Central 17.4, Middle 10.8, Peripheral 6.1. As a share of the annotations: 4.2%, 3.2% and 2.9%. The distribution is skewed: the median image misses 12 cells in Central but a few images miss 40 to 90. This is where there is room to improve, and it is why we built the new decoders.

## 5. TIER1: far fewer misses, but more extra detections

[Figure 3, Figure 9, Table 3, Table 8]

TIER1 uses the same network. It averages four views of each image (original and three flips) and uses a local instead of a global detection threshold. The effect, per image: missed cells fall from 11.4 to 4.3 (change -7.13, 95% CI -8.74 to -5.77), and in Central from 17.4 to 6.6. In total TIER1 misses 1,128 cells instead of 3,010 (1.3% of the annotations instead of 3.6%), and recall rises from 96.4% to 98.7%. TIER1 misses fewer cells in 95% of the images.

The price is more extra interior detections: 15.4 per image instead of 10.7 (change +4.67, CI +3.88 to +5.66), 4,057 instead of 2,825 in total. Precision falls from 96.6% to 95.4%. Each image recovers about 7.1 cells and adds about 4.7 extras, roughly 0.65 extras for every cell recovered. In 72% of the images the cells recovered are at least as many as the extras added (Central 64%, Middle 78%, Peripheral 74%). The F1 score, which weighs both, goes up slightly (96.5% to 97.0%).

## 6. What this does to the total count

[Figure A2, TIER1 panel; Table 5]

Because TIER1 finds 7.1 more cells per image and adds 4.7 extras, its total is about 11.8 cells higher per image than OLD. With border predictions removed, the bias moves from -0.11% to +3.24% (Central +5.1%, Middle +3.1%, Peripheral +1.6%) and the mean absolute error goes from 11.1 to 13.5 cells per image. The shift is +3.70 percentage points (CI +3.40 to +3.99). It is almost the same in every animal (between +2.8 and +4.5), so it is a systematic effect, not noise. The count error per image is not clearly different from OLD once we account for the fact that images of one animal are not independent (CI -2.2 to +6.5 cells). OLD was tuned for the count, so it is no surprise that it is hard to beat there. The two decoders give a different compromise, not a clear winner on this one measure.

## 7. Are the extra detections real errors?

[Figure 12, Table 9]

We looked at where the extras come from. 73% of TIER1's interior extras (2,978 of 4,057) are cells that OLD also marked, so TIER1 mostly kept the extras OLD already had. The rest are new: 5,982 detections are in places where OLD had none, and of these 2,789 are correct, 1,079 are interior extras and 2,114 are near the edge. Brightness does not separate the extras clearly from the correct detections (median 0.58 against 0.65, against 0.08 for background), so a simple brightness filter would not remove them. Some extras may be real cells that the annotators did not mark; we cannot tell this from the annotations alone. A blind review of a sample of extras by an expert would answer it.

## 8. REFINED TIER1 changes almost nothing

[Table 8, last columns; Figure 12 panel (b)]

REFINED TIER1 uses a slightly different threshold and peak distance. Compared with TIER1 the change is tiny: 0.12 fewer missed cells per image and 0.30 more extras per image. More than 99.7% of its interior extras are the same as TIER1's. The two should be considered the same decoder in practice.

## 9. Consistency across animals

[Figure 11, Table 7]

The improvement is not driven by one animal. In every one of the 11 animals TIER1 misses fewer cells (between 4.1 and 12.7 fewer per image) and adds more extras (between 2.9 and 8.7 per image).

## 10. Summary and caveats

- OLD gives a very accurate total count (bias -0.1% when edge predictions are removed), but it misses 3.6% of the annotated cells, mostly in the dense central region, and this is hidden in the total by extra detections that compensate.
- TIER1 and REFINED TIER1 cut the misses by about 62% (3,010 to about 1,100) and raise recall from 96.4% to 98.7%. In exchange they add about 1,200 to 1,300 extra interior detections, and the total count runs about 3.5% above the annotations.
- Which decoder to prefer depends on the goal: OLD for the total count, TIER1 for finding the individual cells.
- Caveats: the scoring rules were decided after looking at RGC-Structured-2 (this affects the scoring, not the network predictions); the ground truth are human dots that may miss cells, so some "extras" may be real; the confidence intervals resample the 11 animals, so they are wide for any measure that differs strongly between animals.
