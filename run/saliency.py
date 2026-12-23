"""Atom-resolved saliency: perturb one ligand atom at a time -> saliency.parquet.

Every condition so far perturbs the ligand wholesale, so none can say which
atoms carry the chemistry. Two arms, both leaving geometry bitwise fixed:

  chemical   one non-carbon atom becomes carbon   does its identity matter?
  steric     one atom leaves the conditioning     does its presence matter?

The chemical arm skips carbons because relabelling carbon to carbon is a
no-op, and the targets are 74% carbon -- the same thing that forces C2 to be
graded, recurring at atom resolution.

Each complex also contributes a `reference` block, the unperturbed C0 scoring,
so dNLL is computable inside this file and nothing joins to results.parquet.

Run as four shards, one per GPU; `python -m analysis.atoms saliency` reads the shards.
"""

import argparse
import csv
import subprocess
from pathlib import Path

import pandas as pd
import torch

from src import complex as cx
from src import metrics, perturb, scoring

ROOT = Path(__file__).resolve().parents[1]
AMINO_ACIDS = 20

# PRE-SPECIFIED 2026-12-17, before the sweep ran and before any output existed.
#
# PRIMARY -- additivity. Sum the single-atom chemical saliencies over a
# complex's atoms and compare the total to that complex's whole-ligand C3
# effect, which sets every atom to carbon at once and is already measured at
# +0.1369 nats. The ratio is bootstrapped over complexes. An interval
# containing 1.0 says the model treats atoms independently; well above 1.0
# says redundancy, the atoms covering for each other, which is the channel
# result recurring one level down; well below 1.0 says synergy.
#
# SECONDARY -- gating. The decoy arms found chemistry read only where occupancy
# is approximately right, so saliency should rise with how well packed an
# atom's own neighbourhood is. Regress per-atom saliency on that atom's contact
# count, with element and complex as covariates, committed here to a POSITIVE
# coefficient before it is fitted.
#
# Contact count is a covariate and NOT a denominator. Dividing saliency by it
# would bias the secondary test towards zero, since the same quantity would
# sit on both sides.
#
# TERTIARY -- by element. The whole-ligand ladder found removing oxygen costs
# 2.17x removing nitrogen. Atom resolution says whether that is a few highly
# salient oxygens or a broad shift, which are different mechanisms.
#
# UNIT OF INFERENCE is the atom CATEGORY -- element, or burial tertile -- and
# never the individual atom. A whole-ligand effect of 0.1369 nats spread over
# about eight non-carbon atoms puts one atom near 0.017, below the per-complex
# resolution of +/-0.019. Per-atom numbers are a picture; category means over
# hundreds of atoms are the result.
ARMS = {"chemical": (perturb.relabel_atom, {"element": perturb.CARBON}),
        "steric": (perturb.hide_atom, {})}


def shard(manifest, index, count):
    """Complexes for this shard, balanced by heavy-atom count rather than by
    row count, because cost runs with the number of atoms perturbed."""
    rows = sorted(csv.DictReader(open(manifest)), key=lambda r: -int(r["n_heavy"]))
    load = [0] * count
    out = [[] for _ in range(count)]
    for r in rows:
        light = load.index(min(load))
        out[light].append(r)
        load[light] += int(r["n_heavy"])
    return out[index]


def sweep(a):
    model, atom_context_num = scoring.load_model(Path(a.checkpoint), a.device, "ligand_mpnn")
    git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True,
                                    text=True, check=True).stdout.strip()
    sha = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    rows = []
    for r in shard(a.manifest, a.shard, a.shards):
        pdb = r["pdb_id"]
        protein, labels = cx.load(
            Path(a.structures) / f"{pdb}_{r['assembly']}.pdb", a.device)
        reference = cx.restrict_to_target(
            protein, labels, (r["chain"], r["resname"], r["resnum"]))
        distance = cx.distance_to_ligand(reference)
        indices = ((distance < a.cutoff) & reference["mask"].bool()).nonzero().flatten()
        native = reference["S"][indices].long()
        everything = torch.ones(len(indices), dtype=torch.bool)
        # Residue-to-atom distances give each atom its own contact count, the
        # covariate the secondary test needs.
        spread = torch.cdist(cx.cbeta(protein)[reference["mask"].bool()][indices],
                             reference["Y"])

        def emit(arm, atom, element, log_probs):
            rows.extend({
                "pdb_id": pdb, "arm": arm, "atom_index": atom, "atom_element": element,
                "seed": a.seed, "row": k, "residue_index": int(reference["R_idx"][i]),
                "chain": reference["chain_letters"][i], "native_aa": int(native[k]),
                "min_dist_to_ligand": float(distance[i]),
                "dist_atom_residue": float(spread[k, atom]) if atom >= 0 else -1.0,
                "log_probs": log_probs[k].tolist(), "n_heavy_ligand": int(r["n_heavy"]),
                "git_sha": sha, "checkpoint": Path(a.checkpoint).name,
            } for k, i in enumerate(indices.tolist()))

        score = lambda state: scoring.score_positions(
            model, cx.features(state, atom_context_num, a.seed),
            bool(a.use_sequence), indices.tolist())[0][:, :AMINO_ACIDS].cpu()

        truth = score(reference)
        emit("reference", -1, -1, truth)
        visible = reference["Y_m"].bool()
        line = [f"{pdb} n={len(indices)} ref={metrics.nll(truth, native.cpu(), everything):.3f}"]
        for arm, (perturbation, kwargs) in ARMS.items():
            keep = visible & (reference["Y_t"] != perturb.CARBON) if arm == "chemical" \
                else visible
            atoms = keep.nonzero().flatten().tolist()
            total = 0.0
            for atom in atoms:
                state = perturb.apply(reference, perturbation, index=atom, **kwargs)
                log_probs = score(state)
                emit(arm, atom, int(reference["Y_t"][atom]), log_probs)
                total += float(metrics.nll(log_probs, native.cpu(), everything)
                               - metrics.nll(truth, native.cpu(), everything))
            line.append(f"{arm}[{len(atoms)}] sum_dnll={total:+.3f}")
        print(" | ".join(line), flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(ROOT / "manifest.csv"))
    p.add_argument("--structures", default=str(ROOT / "data/structures"))
    p.add_argument("--checkpoint",
                   default=str(scoring.LMPNN / "model_params/ligandmpnn_v_32_010_25.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cutoff", type=float, default=12.0)
    p.add_argument("--use_sequence", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--out", default=str(ROOT / "saliency.parquet"))
    sweep(p.parse_args())
