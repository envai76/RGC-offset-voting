"""All trained variants of 4_ablation_and_external.

Every variant is a second-stage fine-tune with the SAME recipe as method 08 (same data, windows, optimiser, EMA, schedule shape) that starts
from the SAME stage-1 checkpoint (1_training `offset_scale_v2`, last epoch, EMA weights). Only the loss changes.
Because the stage-1 network was trained with all heads, an ablation here removes a head from stage 2 only (see README, "Limits").

'loss'    : overrides of rgc_losses.LOSS_DEFAULTS (weight 0 removes the term of a head).
'decoder' : overrides of the frozen TIER1 decoder used to evaluate the variant (a network without a head cannot feed the decoder with it).
"""

# Spacing (pixels) that replaces the scale head in the 'no_scale' decoder. 48 px is the median nearest-neighbour distance of the dots
# (3_baselines/README.md); with merge_factor 0.3 it gives the same merge radius the decoder uses for a typical cell (14.4 px).
CONSTANT_SPACING_PX = 48.0

VARIANTS = {
    # ---- control: the loss of method 08, trained with exactly this code and the same number of epochs as the other variants
    'full': dict(loss={}, decoder={}, note='control: loss of method 08'),

    # ---- part B: head ablation (what does each head give?)
    'no_centroid': dict(loss={'centroid': 0.0}, decoder={}, note='centroid head not trained in stage 2 (the decoder never reads it)'),
    'no_scale': dict(loss={'scale': 0.0}, decoder={'constant_spacing': CONSTANT_SPACING_PX}, note='scale head not trained; decoder uses a constant spacing'),
    'no_mask': dict(loss={'fg': 0.0}, decoder={'use_mask': False}, note='mask head not trained; decoder does not use the mask'),
    'offset_only': dict(loss={'fg': 0.0, 'centroid': 0.0, 'scale': 0.0},
                        decoder={'use_mask': False, 'constant_spacing': CONSTANT_SPACING_PX}, note='only the offset (and its direction/background terms)'),

    # ---- baseline: the usual centre-heat-map detector (CenterNet-style) on the same backbone, same data and same recipe
    'centroid_only': dict(loss={'fg': 0.0, 'offset': 0.0, 'direction': 0.0, 'background': 0.0, 'scale': 0.0, 'centroid': 1.0}, decoder={},
                          note='only the centre heat map is trained; decoded by peaks of the heat map (centre_heatmap_baseline.py)'),

    # ---- baseline: density regression (count = integral of the predicted map), same backbone, data and recipe; localisation only by peaks of the map
    'density_only': dict(loss={'fg': 0.0, 'offset': 0.0, 'direction': 0.0, 'background': 0.0, 'scale': 0.0, 'centroid': 0.0, 'density': 1.0}, decoder={},
                         note='only a density map is trained (Gaussian per dot, sums to 1, x100); evaluated by count and by peaks (density_baseline.py)'),

    # ---- part C: heads coupled inside one differentiable loss term (the vote map)
    'couple_vote': dict(loss={'vote': 1.0}, decoder={}, note='vote map from mask x offset, fixed spread, compared with the centre map'),
    'couple_vote_cent': dict(loss={'vote': 1.0, 'vote_centroid_consistency': 0.5}, decoder={},
                             note='as couple_vote, and the centroid head must agree with the vote map'),
    'couple_scale': dict(loss={'vote': 1.0, 'vote_centroid_consistency': 0.5, 'vote_adaptive_sigma': True}, decoder={},
                         note='as couple_vote_cent, and the spread of every vote comes from the scale head (all four heads in one term)'),
}

DEFAULT_EPOCHS = 15
