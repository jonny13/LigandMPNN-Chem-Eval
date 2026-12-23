"""Ablate the channels the element index enters the network through.

Y_t does not reach the network as an index. It is expanded into a 147-wide
vector -- a 120-wide element one-hot, a 19-way periodic group and an 8-way
period (model_utils.py:1285-1295) -- and *two* layers consume that vector:
features.type_linear, which joins it to the distance and angle features, and
features.y_nodes, which embeds the ligand atoms for the ligand graph. Masking
one and leaving the other is the project's standing failure mode in a new
guise: the chemistry keeps flowing and the ablation reads as a confident null.
Both are masked here.

Zeroing a channel's input columns removes its contribution and leaves
everything else, type_linear's bias included. No forward pass is modified, so
this is the same inference-time intervention on released weights that the rest
of the project uses -- a weight mask rather than a fork.

What it measures needs care. The channels are nearly redundant: (group,
period) is a unique key for all but two of the 117 reachable elements, so
element identity survives in principle under any single ablation. The
measurement is therefore which pathway the learned weights route through, not
what the model could in principle recover. That redundancy is what makes the
comparison informative: the information is the same, so a difference in cost
is a fact about the representation and nothing else.

Writes nothing.
"""

import copy

# Column spans of the 147-wide vector, in model_utils' own concatenation order.
SPANS = {"element": (0, 120), "group": (120, 139), "period": (139, 147)}
CONSUMERS = ("type_linear", "y_nodes")

# C6 is the condition the project has wanted since the proposal: every ligand
# atom still present, still positioned, still in the ligand-ligand distance
# graph, and chemically blank. It is the steric hypothesis as a measurement
# rather than an extrapolation -- C0 minus C6 is what element identity buys,
# and C6 minus C1 is what mere occupancy buys.
#
# The suffix names which channels are masked, so C6 is the full lattice top and
# the six below it are its proper subsets.
ABLATIONS = {
    "C6": ("element", "group", "period"),
    "C6-e": ("element",),
    "C6-g": ("group",),
    "C6-p": ("period",),
    "C6-gp": ("group", "period"),
    "C6-eg": ("element", "group"),
    "C6-ep": ("element", "period"),
}


def ablate(model, channels):
    """A copy of the model with these channels zeroed in both consumers."""
    out = copy.deepcopy(model)
    for name in CONSUMERS:
        weight = getattr(out.features, name).weight
        for channel in channels:
            start, stop = SPANS[channel]
            weight.data[:, start:stop] = 0.0
    return out


def masked_columns(model):
    """Columns that are exactly zero in both consumers, as a set of indices.

    Used by the tests and by the sweep's own assertion: an ablation that did
    not reach the weights is the one failure this condition cannot survive.
    """
    spans = []
    for name in CONSUMERS:
        weight = getattr(model.features, name).weight.data
        spans.append({i for i in range(weight.shape[1]) if not weight[:, i].any()})
    return spans[0] & spans[1]
