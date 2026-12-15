# Dot-supervised counting and localization of retinal ganglion cells (RGCs)

Code, result tables and annotations for the paper *Dot-Supervised Counting and Localization of Retinal Ganglion Cells by Offset Voting, with an Expert Audit of the Reference* (IEEE TMI submission; citation and DOI: see `CITATION.cff`).

A network is trained from one dot per cell. It predicts a foreground mask, an offset to the cell centre, a centre map and the local cell spacing; every foreground pixel votes at its predicted centre, and the decoder turns the vote map into cell positions (the recall-oriented decoder of the paper; see *Names used in the code and in the paper*). Detections are scored cell by cell with one ruler for every method.

## Names used in the code and in the paper

The result files and code use the working names of the development phase. The manuscript uses descriptive names:

| In the code and result files | In the paper | Meaning |
|---|---|---|
| `OLD` | global decoder (GD) | one pass, frame-wide threshold, one radius per frame; tuned for agreement with totals |
| `TIER1` | adaptive decoder (AD) | flip averaging, local vote threshold, spacing-dependent merge radius; tuned for recall (F2) |

Both decoders read the same trained network. `TIER1` is the main decoder of the paper.

## What is where

| Place | Content |
|---|---|
| This GitHub repository | code, per-frame result tables behind the numbers of the paper, dot annotations, count tables, expert-review labels |
| Zenodo ([10.5281/zenodo.25248113](https://doi.org/10.5281/zenodo.25248113)) | microscopy images (TIFF), region masks, network weights (EMA weights only, see Set-up), a copy of everything above |
| [XGB_UNetFuse](https://github.com/envai76/XGB_UNetFuse/tree/main/Dataset/Whole_Dataset) | external RBPMS data set (923 frames, 893 with dots), not copied here |

## Data

| Data set | Frames | Animals | Cells | Use in the paper |
|---|---:|---:|---:|---|
| RGC-Structured (`RGC_Structured/`) | 791 | 33 | 253,612 | training and tuning (split in `1_training/artifacts/structured1_animal_split_manifest.csv`) |
| RGC-Structured-2 (`RGC_Structured_2/`) | 264 | 11 | 84,237 | test set, never used for training or tuning |
| External RBPMS (XGB_UNetFuse) | 923 (893 with dots) | 41 with dots | 303,851 | independent test; split 737 / 156 / 30 of that repository |

All images are 1400 x 1400 pixel fluorescence images of RBPMS-labelled whole-mounted mouse retina. File names are `<animal>-<eye L/R>-<region C/M/P>-<field>`; the dot file of frame `X` is `X_centroids.png`.

Files in this repository: `RGC_Structured*/dots/` (one PNG per frame, one white dot per cell), `RGC_Structured*/*.csv` (manual counts), and for RGC-Structured-2 `RGC_Structured_2/expert_review/`:

- `review_labels.csv`: the expert's decision on 8,861 detections (interior 4,057 and border 4,804; `accepted` or `rejected`) of the TIER1 (adaptive) decoder that had no matching dot.
- `review_decisions.json`, `review_data.js`: the same decisions in the format of the review tool, and the candidate positions shown to the reviewer.

The reference dots were **not** changed by the review; the labels are reported next to them.

## Set-up

1. Create the environment: `pip install -r requirements.txt` (Python 3.10, one NVIDIA GPU for training and decoding).
2. Download from Zenodo and unpack into this folder, so that the layout is `RGC_Structured_2/images/*.tif`, `RGC_Structured/images/*.tif`, `RGC_Structured/Regions/*.png`.
3. Weights: `weights_inference.zip` holds the EMA weights of the main network (52 + 40 epochs) and of its stage-1 starting point (`main_network_52_plus_40_epochs_ema.pth`, `stage1_epoch_052_ema.pth`). The optimizer state was removed to make the files 4 times smaller (about 100 MB each). Copy a file to the path the code expects, e.g. the main network to `1_training/artifacts/training/08_geometry_consistent_finetune/latest.pth`, and the stage-1 file to `1_training/artifacts/training/offset_scale_v2/checkpoint_epoch_052.pth`. These files are enough for inference, decoding, evaluation and for training the variants of `4_ablation_and_external` from stage 1; they cannot resume the original training runs.
4. External data: clone XGB_UNetFuse next to this folder (`XGB_UNetFuse/Dataset/...`) or set the environment variable `RGC_EXTERNAL_ROOT`.

All scripts find the repository root by looking for the folder `RGC_Structured_2`; run them from their own folder.

## Folders (in the order of the pipeline)

| Folder | Content |
|---|---|
| `1_training` | animal split, window dataset, stage-1 training (52 epochs), calibration, and the 40-epoch fine-tune that gives the main network (notebook 08) |
| `2_decoder` | the TIER1 (adaptive, AD) decoder: calibration, frozen settings, evaluation, Bland-Altman, regional results |
| `3_baselines` | scoring ruler (`baseline_common.py`) and the Cellpose-SAM baselines (zero-shot and fine-tuned on dots) |
| `4_ablation_and_external` | head ablation, seeds, centre-heat-map baseline, external data evaluation, expert-review tables (`review_status_table.py`, `review_crossref.py`); see its README |
| `5_merge_rules` | merge-rule and count-agreement analysis |

Result tables live in the `artifacts/` folder of each version; the per-frame table of the main result is `2_decoder/artifacts/tier1_refined_calibration/three_way_refined_evaluation_per_image.csv` (rows with `decoder == 'tier1'`).

## Ruler (one for every method and data set)

Greedy one-to-one matching of predictions to dots: within 25 px = correct detection, within 45 px = same cell with the dot placed slightly off, otherwise missed cell or additional detection. Additional detections within 35 px of the frame edge are not counted in precision. Uncertainty: bootstrap over animals (5,000 resamples, seed 0).

## What is not included

Marked-up and DIC image folders, intermediate tiles and the training checkpoints of every ablation run (about 5 GB). The notebooks are saved without outputs; the numbers of the paper are in the result tables.

## Known limitations of the release

- The notebooks were written during the project and call each other through the folder layout above; they were not rewritten into a package.
- The paper's figure scripts are not included in this first release.
- Paths inside some result and provenance files were replaced by `<PROJECT_ROOT>` and similar placeholders.

## Licence

Code: MIT (`LICENSE`). Data and weights: CC BY 4.0 (stated on the Zenodo record).
