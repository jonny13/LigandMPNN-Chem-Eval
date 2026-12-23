"""C5: each target scored against a library of posed decoy ligands.

Positions are the ones the true ligand defines, so every decoy row pairs with
a C0 row in results.parquet and dNLL means the same thing it means everywhere
else. The decoy replaces the ligand tensors outright rather than editing them:
it is a different molecule with a different atom count, which is the one
condition that moves geometry.

Writes data/ligands.npz, a cache of the target ligands that make up the
candidate pool, and decoys.parquet.
"""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import complex as cx
from src import decoys, metrics, perturb, scoring

ROOT = Path(__file__).resolve().parents[1]
AMINO_ACIDS = 20

# A decoy changes shape and chemistry at once, and among real ligands the two
# cannot be separated by extrapolating to matched shape, because matching shape
# closely enough also matches chemistry. Permuting the elements of an
# already-posed decoy varies chemistry at *identical* shape, which is the
# contrast the regression could not reach. Both arms are scored in the same
# pass so the pose is guaranteed common to them.
ARMS = (("C5", perturb.true_ligand, {}),
        ("C5-perm", perturb.permute_elements, {"target": 1.0}))


def pool(a):
    """Heavy-atom coordinates and element indices of every target ligand."""
    cache = Path(a.ligands)
    if cache.exists():
        return dict(np.load(cache))
    out = {}
    for r in csv.DictReader(open(a.manifest)):
        protein, labels = cx.load(
            Path(a.structures) / f"{r['pdb_id']}_{r['assembly']}.pdb", "cpu")
        keep = cx.target_mask(labels, (r["chain"], r["resname"], r["resnum"]))
        out[r["pdb_id"]] = np.concatenate(
            [protein["Y"][keep].numpy(), protein["Y_t"][keep].numpy()[:, None]], 1)
        print(f"{r['pdb_id']} {r['resname']} {len(out[r['pdb_id']])} heavy", flush=True)
    np.savez(cache, **out)
    return out


def sweep(a):
    ligands = pool(a)
    model, atom_context_num = scoring.load_model(Path(a.checkpoint), a.device, "ligand_mpnn")
    git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True,
                                    text=True, check=True).stdout.strip()
    sha = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    rows = []
    for r in csv.DictReader(open(a.manifest)):
        pdb = r["pdb_id"]
        protein, labels = cx.load(
            Path(a.structures) / f"{pdb}_{r['assembly']}.pdb", a.device)
        reference = cx.restrict_to_target(
            protein, labels, (r["chain"], r["resname"], r["resnum"]))
        distance = cx.distance_to_ligand(reference)
        indices = ((distance < a.cutoff) & reference["mask"].bool()).nonzero().flatten()
        native = reference["S"][indices].long()
        everything = torch.ones(len(indices), dtype=torch.bool)
        resolved = reference["mask"].bool().cpu().numpy()
        keepout = np.concatenate([
            protein["X"][resolved].reshape(-1, 3).cpu().numpy(),
            cx.cbeta(protein)[resolved].cpu().numpy()])
        truth = ligands[pdb][:, :3]
        # A decoy has to be as clear of the protein as the real ligand is, and
        # never closer than a hard steric contact. Real ligands come as close
        # as 1.77 A to a backbone or CB atom, so a fixed 2 A floor alone would
        # have rejected poses the crystallographer accepted.
        clearance = min(a.clash,
                        np.sqrt(((truth[:, None] - keepout[None]) ** 2).sum(-1)).min())
        library = decoys.library(
            truth, [(n, v[:, :3]) for n, v in ligands.items() if n != pdb],
            keepout, count=a.count, clash=clearance)
        line = [f"{pdb} n={len(indices)} k={len(library)}"]
        for score, name, coords in library:
            posed = dict(reference)
            posed["Y"] = torch.tensor(coords, dtype=torch.float32, device=a.device)
            posed["Y_t"] = torch.tensor(
                ligands[name][:, 3], dtype=torch.int32, device=a.device)
            posed["Y_m"] = torch.ones_like(posed["Y_t"])
            # Silent element loss: an element outside the table maps to index 0,
            # which the mask then drops, so the decoy would be scored short of
            # the atoms it is supposed to have.
            assert int(posed["Y_t"].min()) > 1, f"{pdb} {name}: decoy element masked out"
            cell = [f"{name}:{score:.2f}"]
            for condition, perturbation, kwargs in ARMS:
                # apply() asserts the coordinates never move, which is the
                # whole point of this arm: same pose, different chemistry.
                state = perturb.apply(posed, perturbation, **kwargs)
                features = cx.features(state, atom_context_num, a.seed)
                scored = scoring.score_positions(
                    model, features, bool(a.use_sequence), indices.tolist())[0]
                log_probs = scored[:, :AMINO_ACIDS].cpu()
                displaced = perturb.displacement_fraction(posed, state)
                rows.extend({
                    "pdb_id": pdb, "decoy": name, "condition": condition,
                    "seed": a.seed, "row": k,
                    "overlap": float(score), "mismatch": float(1 - score),
                    "displacement_fraction": displaced,
                    "n_heavy_decoy": len(coords), "n_heavy_ligand": int(r["n_heavy"]),
                    "residue_index": int(reference["R_idx"][i]),
                    "chain": reference["chain_letters"][i], "native_aa": int(native[k]),
                    "min_dist_to_ligand": float(distance[i]),
                    "log_probs": log_probs[k].tolist(), "git_sha": sha,
                    "checkpoint": Path(a.checkpoint).name,
                } for k, i in enumerate(indices.tolist()))
                cell.append(f"{metrics.nll(log_probs, native.cpu(), everything):.3f}")
            line.append(":".join(cell))
        print(" ".join(line), flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(ROOT / "manifest.csv"))
    p.add_argument("--structures", default=str(ROOT / "data/structures"))
    p.add_argument("--ligands", default=str(ROOT / "data/ligands.npz"))
    p.add_argument("--checkpoint",
                   default=str(scoring.LMPNN / "model_params/ligandmpnn_v_32_010_25.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cutoff", type=float, default=12.0)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--clash", type=float, default=2.0)
    p.add_argument("--use_sequence", type=int, default=1)
    p.add_argument("--out", default=str(ROOT / "decoys.parquet"))
    sweep(p.parse_args())
