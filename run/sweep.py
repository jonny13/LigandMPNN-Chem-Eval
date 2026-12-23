"""Conditions x complexes -> results.parquet, one row per scored residue.

Rows carry the git SHA, suffixed -dirty when uncommitted or untracked changes
could have produced them, so a row that cannot be traced to a configuration is
discardable. Scoring is single_aa_score with use_sequence=1: the scored position
ranks first, seeing backbone and ligand but no sequence context, which G1
measured to be exactly seed-invariant. Positions are fixed per complex from the
unperturbed state, because C1 masks the ligand and distance to it then has no
meaning. contact_type is left to run/annotate.py, which needs no scoring.
"""

import argparse
import csv
import subprocess
from pathlib import Path

import pandas as pd
import torch

from src import complex as cx
from src import channels, metrics, perturb, scoring

ROOT = Path(__file__).resolve().parents[1]
AMINO_ACIDS = 20  # the model emits 21 logits; X is dropped, and asserted never to win
PROTEIN_MPNN = "proteinmpnn_v_48_002.pt"


def models(conditions, checkpoint, device):
    """One model per condition. PMPNN swaps the weights; C6* mask columns of them."""
    paths = {n: ((Path(checkpoint).with_name(PROTEIN_MPNN), "protein_mpnn") if n == "PMPNN"
                 else (Path(checkpoint), "ligand_mpnn")) for n in conditions}
    loaded = {p: scoring.load_model(p, device, k) for p, k in set(paths.values())}
    bundle = {}
    for name, (path, kind) in paths.items():
        model, atom_context_num = loaded[path]
        if name in channels.ABLATIONS:
            model = channels.ablate(model, channels.ABLATIONS[name])
            masked = channels.masked_columns(model)
            expected = {i for c in channels.ABLATIONS[name]
                        for i in range(*channels.SPANS[c])}
            # An ablation that never reached the weights is this condition's
            # one fatal failure, and it would read as a clean null.
            assert expected <= masked, f"{name}: channel mask did not reach both consumers"
        bundle[name] = (model, atom_context_num, kind, path.name)
    return bundle


def sweep(a):
    bundle = models(a.conditions, a.checkpoint, a.device)
    git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True,
                                    text=True, check=True).stdout.strip()
    # --dirty alone ignores untracked files, and sweep.py itself was one of those.
    sha = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    rows = []
    for r in csv.DictReader(open(a.manifest)):
        path = Path(a.structures) / f"{r['pdb_id']}_{r['assembly']}.pdb"
        protein, labels = cx.load(path, a.device)
        reference = cx.restrict_to_target(
            protein, labels, (r["chain"], r["resname"], r["resnum"]))
        distance = cx.distance_to_ligand(reference)
        indices = ((distance < a.cutoff) & reference["mask"].bool()).nonzero().flatten()
        native = reference["S"][indices].long()
        everything = torch.ones(len(indices), dtype=torch.bool)
        line = [f"{r['pdb_id']} n={len(indices)}"]
        for name in a.conditions:
            fn, kwargs = perturb.CONDITIONS[name]
            state = perturb.apply(reference, fn, **kwargs)
            model, atom_context_num, kind, checkpoint = bundle[name]
            features = cx.features(state, atom_context_num, a.seed, model_type=kind)
            scored = scoring.score_positions(
                model, features, bool(a.use_sequence), indices.tolist())[0]
            assert int(scored.argmax(-1).max()) < AMINO_ACIDS, f"{r['pdb_id']} {name}: X won"
            log_probs = scored[:, :AMINO_ACIDS].cpu()
            displaced = perturb.displacement_fraction(reference, state)
            # `row` is the position's rank within the complex. It is the key
            # (pdb_id, chain, residue_index) is not: parse_PDB drops insertion
            # codes, so 13 complexes collide on that triple and a merge on it
            # would silently fan out.
            rows.extend({
                "pdb_id": r["pdb_id"], "condition": name, "seed": a.seed, "row": k,
                "residue_index": int(reference["R_idx"][i]),
                "chain": reference["chain_letters"][i], "native_aa": int(native[k]),
                "min_dist_to_ligand": float(distance[i]), "log_probs": log_probs[k].tolist(),
                "displacement_fraction": displaced, "n_heavy_ligand": int(r["n_heavy"]),
                "git_sha": sha, "checkpoint": checkpoint,
            } for k, i in enumerate(indices.tolist()))
            line.append(f"{name} nll={metrics.nll(log_probs, native.cpu(), everything):.3f}")
        print(" | ".join(line), flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", nargs="+", default=list(perturb.CONDITIONS))
    p.add_argument("--manifest", default=str(ROOT / "manifest.csv"))
    p.add_argument("--structures", default=str(ROOT / "data/structures"))
    p.add_argument("--checkpoint",
                   default=str(scoring.LMPNN / "model_params/ligandmpnn_v_32_010_25.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cutoff", type=float, default=12.0)
    p.add_argument("--use_sequence", type=int, default=1)
    p.add_argument("--out", default=str(ROOT / "results.parquet"))
    sweep(p.parse_args())
