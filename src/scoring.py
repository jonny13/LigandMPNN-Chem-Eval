"""Load a LigandMPNN checkpoint and score a chosen set of residue positions.

`single_aa_score` recomputes all L positions on every iteration of its loop and
keeps only `log_probs[:, idx, :]`. Restricting the loop to a chosen index set is
therefore exact rather than approximate; notebooks/01-gates asserts the equality.

`use_sequence` is inverted relative to its name: True ranks the scored position
first in the decoding order, so it sees no sequence context; False ranks it
last, so it sees every other native residue.
"""

import sys
from pathlib import Path

import torch

LMPNN = Path(__file__).resolve().parents[2] / "LigandMPNN"


def vendored():
    """Put the vendored LigandMPNN checkout on sys.path; it is not a package."""
    if str(LMPNN) not in sys.path:
        sys.path.insert(0, str(LMPNN))


def load_model(checkpoint, device, model_type="ligand_mpnn"):
    """Returns the model in eval mode and the checkpoint's atom_context_num."""
    vendored()
    from model_utils import ProteinMPNN

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    atom_context_num = state["atom_context_num"] if model_type == "ligand_mpnn" else 1
    model = ProteinMPNN(
        node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3,
        k_neighbors=state["num_edges"], device=device,
        atom_context_num=atom_context_num, model_type=model_type,
        ligand_mpnn_use_side_chain_context=False,
    )
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval(), atom_context_num


def decoding_order(use_sequence, idx, randn):
    """The decoding order single_aa_score builds when scoring position `idx`."""
    base = 1.0 if use_sequence else 0.0
    order_mask = torch.full_like(randn[0], base)
    order_mask[idx] = 1.0 - base
    return torch.argsort((order_mask + 0.0001) * torch.abs(randn))


@torch.no_grad()
def score_positions(model, feature_dict, use_sequence, indices):
    """Log probabilities at `indices` only, shape [batch, len(indices), 21].

    Transcribed from ProteinMPNN.single_aa_score with the position loop
    restricted; the module docstring says why that is lossless.
    """
    from model_utils import cat_neighbors_nodes

    S_enc, mask_enc = feature_dict["S"], feature_dict["mask"]
    randn, B_decoder = feature_dict["randn"], feature_dict["batch_size"]
    B, L = S_enc.shape
    h_V_enc, h_E_enc, E_idx_enc = model.encode(feature_dict)
    out = torch.zeros([B_decoder, len(indices), 21], device=S_enc.device).float()

    for n, idx in enumerate(indices):
        # "p is decoded before q", which the original builds as an L*L*L einsum
        # over one-hot permutations. Ranks give the same exact 0.0/1.0 entries.
        rank = torch.argsort(decoding_order(use_sequence, idx, randn), dim=-1)
        E_idx = E_idx_enc.repeat(B_decoder, 1, 1)
        mask_attend = torch.gather(
            (rank.unsqueeze(-1) > rank.unsqueeze(-2)).float(), 2, E_idx
        ).unsqueeze(-1)
        mask_1D = mask_enc.view([B, L, 1, 1])
        mask_bw, mask_fw = mask_1D * mask_attend, mask_1D * (1.0 - mask_attend)

        h_V = h_V_enc.repeat(B_decoder, 1, 1)
        h_E = h_E_enc.repeat(B_decoder, 1, 1, 1)
        h_S = model.W_s(S_enc.repeat(B_decoder, 1))
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_fw = mask_fw * cat_neighbors_nodes(h_V, h_EX, E_idx)
        mask = mask_enc.repeat(B_decoder, 1)
        for layer in model.decoder_layers:
            h_ESV = mask_bw * cat_neighbors_nodes(h_V, h_ES, E_idx) + h_EXV_fw
            h_V = layer(h_V, h_ESV, mask)

        out[:, n, :] = torch.log_softmax(model.W_out(h_V), dim=-1)[:, idx, :]
    return out
