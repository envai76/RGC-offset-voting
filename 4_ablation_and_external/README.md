# 4_ablation_and_external: head ablation and coupled loss for P5

New folder, new code. Nothing in 1_training, 2_decoder or 3_baselines was changed. The code reuses (and is checked against) the data, targets, loss, decoder and scoring ruler of the existing notebooks.

## What this folder answers

| Question | Where |
|---|---|
| **B1.** Which part of the TIER1 decoder gives the gain over OLD? | `01_decoder_ablation.ipynb` (no training) |
| **B2.** What does each head give (mask, centroid, scale)? | `02_train_variants.ipynb` + `03_evaluate_variants.ipynb` (variants `no_centroid`, `no_scale`, `no_mask`, `offset_only` against the control `full`) |
| **C.** Does tying the heads together in the loss help? | variants `couple_vote`, `couple_vote_cent`, `couple_scale` |

## Run order (kernel `torch_env`; start every notebook from this folder)

1. `00_verify_setup.ipynb`, 10 to 15 min, trains nothing. **Check 1 and 4 must pass.** Check 3 shows whether the new loss term is too large. Check 5 gives seconds per epoch.
2. `01_decoder_ablation.ipynb`, about 1 h (first set `SAMPLE_LIMIT = 6` for a 3-minute test).
3. `02_train_variants.ipynb`, the GPU time is decided by check 5. Resumable. Put the variants you want first in `TO_RUN`.
4. `03_evaluate_variants.ipynb` with `STAGE = 'tuning'`, then `STAGE = 'test'`.

## The coupled loss (part C)

In method 08 every loss term compares one head with its own target. The heads are tied only through the shared backbone and through targets that come from the same dots. The new term makes three heads meet in one differentiable expression (`rgc_losses.vote_map`):

1. Every pixel votes at (its position + its predicted offset). Bilinear splatting keeps this differentiable with respect to the offset.
2. The vote is weighted by the predicted foreground probability (mask head) and divided by the target area of the cell, so that a perfect cell sums to one vote.
3. The votes are blurred and compared with the target centre map built from the dots (soft dice + normalised absolute error).
4. `couple_vote_cent`: the centroid head must also agree with the vote map.
5. `couple_scale` (adaptive): the blur width of every vote comes from the scale head (spacing / 16 px, between 1.5 and 5 px), and the target map uses the true spacing of each dot in the same way. Mask, offset, scale and centroid then all appear in one term.

Check 2 of notebook 00 verifies the construction: fed with the ground truth, the vote map equals the target map.

## Limits to state in the paper

- **Stage-2 ablation only.** All variants start from the same stage-1 checkpoint (`offset_scale_v2`), which was trained with all heads. Removing a head here removes it from the fine-tune only. A full ablation (both stages from scratch) would need about 8 h more per variant (stage 1 took about 8.4 h by file time stamps).
- **Reduced epochs.** The control `full` and all variants use the same number of epochs (default 15, not 40). The 40-epoch network of the report is included as `method08_40ep` for reference only; it is not a matched comparison.
- **Weights of the new terms are not tuned.** `vote = 1.0`, `vote_centroid_consistency = 0.5`, spread = spacing / 16. They are the first values; check 3 of notebook 00 shows if the gradient is too large.
- **Variants without a head use a modified decoder** (no mask: no mask gating and unit vote weights; no scale: constant spacing of 48 px). This is stated in `variants.py`.
- **One training run per variant** (one seed). Differences smaller than the animal-level interval should not be interpreted.
- **Nothing here has been run yet.** The code was written and checked by reading it; only the loss and the vote map had small tests (identical to the 08 loss; vote map equal to the target with ground-truth input) before the construction was fixed once. Notebook 00 repeats these checks.

## Files

- `rgc_data.py`, `rgc_model.py`, `rgc_losses.py`: data/targets, network, losses (copy of 08 plus the new terms).
- `rgc_decode.py`: full-image prediction, flip averaging, decoder with switches (OLD to TIER1).
- `rgc_eval.py`: evaluation with the ruler of `3_baselines/baseline_common.py`, tuning grids, paired animal-level bootstrap.
- `variants.py`: the list of variants. `train_variant.py`: resumable training (also usable from a terminal).
- `artifacts/`: created by the notebooks (`training/<variant>/`, `decoder_ablation/`, `variants_eval/`).
