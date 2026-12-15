# 3_baselines: baseline comparison for P5

Compares our three decoders (OLD, TIER1, REFINED TIER1) with published baselines on **RGC-Structured-2** (264 images, 11 animals), with the **same scoring ruler** for every method.

## Run order

Kernel for all notebooks: conda environment **`torch_env`** (cellpose 4.2.1, torch 2.5.1, CUDA). Run them one after another (the GPU memory of 01 and 02 together is too much).

| Notebook | What | Runtime (RTX 4070 Ti SUPER) | Status |
|---|---|---|---|
| `01_cellpose_sam_zero_shot.ipynb` | Cellpose-SAM (`cpsam`), no training; thresholds tuned on RGC-Structured tuning animals | about 20 min | tested on a 6-image sample |
| `02_cellpose_sam_finetuned_on_dots.ipynb` | Cellpose-SAM fine-tuned on dot-derived pseudo-masks, RGC-Structured training animals | about 1 to 1.5 h training + 30 min | tested on a tiny sample (8 images, 3 epochs) |
| `03_stardist_dots_UNTESTED.ipynb` | StarDist trained on the same pseudo-masks | not known | **not tested**: StarDist is not installed (see the first cell) |
| `04_compare_all_methods.ipynb` | Tables, confidence intervals, paired differences, figures | about 1 min | tested with our three decoders and with a fake baseline |

Notebook 04 can be re-run after every baseline; methods whose results do not exist yet are skipped.
Outputs go to `artifacts/<method>/` and `artifacts/comparison/`.

## Round 2 (re-tuned baselines; round 1 is kept untouched)

Round 1 = notebooks 01, 02 and 04 as first run (outputs in `artifacts/cellpose_sam_zero_shot/`, `artifacts/cellpose_sam_finetuned_dots/`, `artifacts/comparison/`).
Round 2 repeats two selection steps that were found to be weak, **without deleting or overwriting anything from round 1**:

| Notebook | What | Output folder | Runtime | Status |
|---|---|---|---|---|
| `05_cellpose_sam_zero_shot_wider_grid.ipynb` | zero-shot: the F1 optimum of notebook 01 lay on the edge of the grid; the grid is widened (cell-probability up to 3, flow thresholds 0.6 and 1.0 added) and the two settings are selected again | `artifacts/cellpose_sam_zero_shot_v2/` | about 15 to 25 min | tested on 6 images; the branch that copies unchanged results was not executed |
| `06_cellpose_sam_finetuned_checkpoint_reselection.ipynb` | fine-tuned: in notebook 02 every checkpoint scored about zero at the default thresholds, so the epoch was chosen by accident; every checkpoint (epochs 10, 20, 30, 40) now gets its own best thresholds, no retraining | `artifacts/cellpose_sam_finetuned_dots_v2/` | about 40 to 60 min, plus about 10 min if the choice changes | tested on 6 images; the branch that copies unchanged results was not executed |
| `04_compare_all_methods.ipynb` with `ROUND = 2` (or environment variable `COMPARISON_ROUND=2`) | same tables and figures; a folder ending in `_v2` replaces the original folder of the same name | `artifacts/comparison_v2/` | about 1 min | round switch tested on a copy of round 1 |

Run 05 and 06 one after the other (not at the same time), then 04 with `ROUND = 2`. Round 1 stays the default of 04.
The protocol (tuning animals, F2 / F1 rule, ruler, RGC-Structured-2 only for the final evaluation) is identical in both rounds; only the search grid (05) and the checkpoint rule (06) change.

## Protocol (fixed before any baseline was run)

- **Test set:** RGC-Structured-2, 264 images. Never used for training or tuning of any method.
- **Tuning set:** the RGC-Structured animals 15, 20, 23, 47 (96 images), the same animals that were used to tune our decoders. Animals 18, 29, 31 are not used.
- **Training set (fine-tuned baselines only):** the 26 RGC-Structured training animals (623 images), dot supervision only.
- **Ruler:** strict 25 px, rescue 45 px, border 35 px, greedy nearest-first matching. Precision counts interior additional detections only; border detections are reported but not counted. The code is copied from notebook 10 of 2_decoder, and `baseline_common.py` was checked to reproduce our stored results exactly (per image, for all three decoders).
- **Predicted cell positions of mask-based baselines:** centroids of the predicted masks.
- **Selection of the baseline settings:** for every baseline two settings are chosen from the same tuning grid, the best **F2** (a miss counts four times as much as an additional detection; the objective of TIER1) and the best **F1**. Both are reported.
- **Confidence intervals:** animal-level bootstrap (5,000 resamples of the 11 animals), the same resampled animals for every method (paired).
- **Speed:** seconds per 1400 x 1400 frame for the complete pipeline (read image, network, post-processing), GPU, after a warm-up.

## Assumptions of the baselines (to state in the paper)

- **Dot-derived pseudo-masks.** Mask-based baselines need masks, we only have dots. Every dot becomes a disk of radius **12 px** (`DISK_RADIUS`); each pixel belongs to its nearest dot, so disks never overlap. The radius is a choice (the median nearest-neighbour distance between dots is about 48 px). If a reviewer asks, notebook 02 can be repeated with other radii (change `DISK_RADIUS`; the model name contains the radius).
- **Fine-tuning settings** of Cellpose-SAM are the library defaults (learning rate 1e-5, weight decay 0.1, patches of 256 px), 40 epochs, checkpoint chosen on the tuning animals. They were not optimised further.
- **Zero-shot Cellpose-SAM is a strong baseline here.** In a 6-image smoke test it already found about 97% of the annotated cells at roughly 1.7 s per frame. Please do not expect the comparison to be one-sided.

## Not done yet

- **P2PNet** (point-supervised counting): needs the official repository and its pretrained backbone; I did not write an untested integration. Decide whether to include it.
- **GeoCell and XGB-UNetFuse** (your earlier methods): their code and weights are not in this project folder.
- **Foundation models other than Cellpose-SAM** (for example micro-SAM): not installed.

## Files

- `baseline_common.py`: data splits, dot extraction, scoring ruler, metrics, pseudo-masks, bootstrap.
- `cellpose_helpers.py`: Cellpose-SAM inference, threshold tuning, evaluation, timing (shared by 01 and 02).
- `artifacts/our_methods_timing.json`: speed of our decoders, measured on 2026-11-20 on the same GPU (TIER1 1.66 s per frame, OLD 0.49 s).
