"""Decoys and single atoms: what fills the pocket, and which atoms matter.

    python -m analysis.atoms shape      the decoy regression and its gate
    python -m analysis.atoms decoychem  chemistry at identical shape
    python -m analysis.atoms saliency   one atom at a time

Pre-registered parts only. The diagnostics that showed the shape intercept
unidentifiable were written after seeing their results and are not kept here.
"""

import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from src import frames, metrics

# --- shape -----------------------------------------------------------------
# Pre-specified 2026-12-06, before any decoy had been scored. The gate asks
# whether the library spans enough shape match to identify an intercept, read
# as the mean per-complex spread of mismatch reaching SPREAD. The distance the
# line is extrapolated is reported beside it, because a gate on spread alone
# would pass a library that is wide but entirely far from the target's shape.
SPREAD = 0.15
FINE = (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)

# --- decoychem -------------------------------------------------------------
# Pre-specified 2026-12-17, while the sweep ran and before its output existed.
# PRIMARY: is the chemistry cost at identical shape resolvably above zero? A
# conditioning that read a decoy only as occupied volume would put it at zero
# whatever the pose. SECONDARY, the one worth reporting: that cost divided by
# displacement, against the true ligand's 0.237 nats per unit. THIRD: its
# slope on shape mismatch. No intercept at zero mismatch is reported -- that
# is the error the shape diagnostics document.
TRUE_LIGAND_SLOPE = 0.237
MISMATCH_BINS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)

# --- saliency --------------------------------------------------------------
# Pre-specified 2026-12-17, before the sweep ran. PRIMARY: summed single-atom
# chemical saliency against the whole-ligand C3 effect; 1.0 means the model
# treats atoms independently, above means redundancy, below means synergy.
# SECONDARY: the contact-count coefficient is committed to be POSITIVE
# before it is fitted; contact count is a covariate and never a denominator,
# or the same quantity would sit on both sides. TERTIARY: by element.
# The unit of inference is the atom CATEGORY, never the individual atom.
POCKET = 5.0
CONTACT = 5.0
ELEMENTS = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br"}


def placements(decoys, results, manifest, ligands, cutoff):
    """One row per (complex, decoy): shape mismatch, chemical distance, mean dNLL."""
    scored = pd.read_parquet(results)
    scored = scored[scored.condition == "C0"]
    truth = {pdb: (np.stack(g.log_probs.values), g.min_dist_to_ligand.values)
             for pdb, g in scored.groupby("pdb_id", sort=False)}
    resname = {r["pdb_id"]: r["resname"] for r in csv.DictReader(open(manifest))}
    fractions = {}
    for pdb, atoms in dict(np.load(ligands)).items():
        counts = np.bincount(atoms[:, 3].astype(int), minlength=120).astype(float)
        fractions[pdb] = counts / counts.sum()

    rows = []
    for (pdb, decoy), group in pd.read_parquet(decoys).groupby(
            ["pdb_id", "decoy"], sort=False):
        group = group.reset_index(drop=True)
        reference, distance = truth[pdb]
        assert np.allclose(distance, group.min_dist_to_ligand.values, atol=1e-3), (
            f"{pdb} {decoy}: decoy rows are misaligned with C0")
        near = (group.min_dist_to_ligand < cutoff).values
        native = group.native_aa.values[near]
        cost = (reference[near][np.arange(len(native)), native]
                - np.stack(group.log_probs.values)[near][np.arange(len(native)), native])
        rows.append({
            "pdb": pdb, "decoy": decoy, "mismatch": float(group.mismatch[0]),
            "n_decoy": int(group.n_heavy_decoy[0]),
            "n_ligand": int(group.n_heavy_ligand[0]),
            "same_species": resname[pdb] == resname[decoy],
            # Total variation between element fractions: 0 identical, 1 disjoint.
            "composition": float(0.5 * np.abs(fractions[pdb] - fractions[decoy]).sum()),
            "dnll": float(cost.mean())})
    return pd.DataFrame(rows)


def shape(a):
    frame = placements(a.decoys, a.results, a.manifest, a.ligands, a.cutoff)
    spread = frame.groupby("pdb").mismatch.agg(lambda m: m.max() - m.min())
    print(f"{len(frame)} decoy placements over {frame.pdb.nunique()} complexes, "
          f"{frame.decoy.nunique()} distinct decoy molecules")
    print(f"mismatch {frame.mismatch.min():.3f} to {frame.mismatch.max():.3f}, "
          f"median {frame.mismatch.median():.3f}")
    print(f"per-complex spread {spread.mean():.3f} mean, {spread.min():.3f} worst; "
          f"line extrapolated from {frame.groupby('pdb').mismatch.min().mean():.3f} to 0")
    print(f"\nGATE enough spread to identify an intercept: "
          f"{'PASS' if spread.mean() >= SPREAD else 'FAIL'} "
          f"({spread.mean():.3f} against {SPREAD})")

    print("\n--- the pre-registered estimator, unaltered ---")
    lines = {pdb: np.polyfit(g.mismatch, g.dnll, 1)[::-1]
             for pdb, g in frame.groupby("pdb") if g.mismatch.nunique() > 1}
    keys = sorted(lines)
    for name, index in (("intercept at matched shape", 0), ("slope per unit mismatch", 1)):
        mean, lo, hi = metrics.over_complexes(
            lambda sample, i=index: float(np.mean([lines[k][i] for k in sample])), keys)
        print(f"{name:>26} {mean:+.4f} nats [{lo:+.4f}, {hi:+.4f}] "
              f"over {len(keys)} complexes")
    print("\nthis intercept is NOT the cost of chemistry at matched shape; posing a\n"
          "decoy changes shape and chemistry together, so the two do not separate here")


def arms(path):
    """One row per placement: its mismatch, displacement and chemistry cost.

    C0 cancels -- both arms are differenced against the same reference -- so
    this never joins to results.parquet and carries no alignment risk.
    """
    frame = pd.read_parquet(path)
    blocks = {c: g.reset_index(drop=True)
              for c, g in frame.groupby("condition", sort=False)}
    base, permuted = blocks["C5"], blocks["C5-perm"]
    key = ["pdb_id", "decoy", "row", "native_aa", "mismatch"]
    assert base[key].equals(permuted[key]), "the two decoy arms are misaligned"
    native = base.native_aa.to_numpy()
    pick = lambda f: np.stack(f.log_probs.to_numpy())[np.arange(len(native)), native]
    rows = pd.DataFrame({
        "pdb": base.pdb_id.to_numpy(), "decoy": base.decoy.to_numpy(),
        "mismatch": base.mismatch.to_numpy(),
        "displacement": permuted.displacement_fraction.to_numpy(),
        "distance": base.min_dist_to_ligand.to_numpy(),
        "cost": pick(base) - pick(permuted)})
    rows = rows[rows.distance < POCKET]
    return rows.groupby(["pdb", "decoy"]).agg(
        cost=("cost", "mean"), mismatch=("mismatch", "first"),
        displacement=("displacement", "first")).reset_index()


def decoychem(a):
    frame = arms(a.paired)
    print(f"{len(frame)} placements over {frame.pdb.nunique()} complexes, "
          f"{POCKET} A pocket\n")
    mean, lo, hi = metrics.bootstrap(frame.groupby("pdb").cost.mean().to_numpy())
    print("--- PRIMARY: is there a chemistry cost at identical shape? ---")
    print(f"  dNLL from permuting a posed decoy's elements  {mean:+.4f} [{lo:+.4f},{hi:+.4f}]")
    print("  resolvably above zero:", "yes" if lo > 0 else "no")

    print("\n--- SECONDARY: against the true ligand's dose-response ---")
    point, low, high = frames.rate(frame)
    print(f"  mean displacement {frame.displacement.mean():.3f}")
    print(f"  decoy slope      {point:.4f} nats per unit [{low:.4f},{high:.4f}]")
    print(f"  true ligand C2   {TRUE_LIGAND_SLOPE:.4f}")
    print(f"  ratio            {point / TRUE_LIGAND_SLOPE:.2f}")

    print("\n--- THIRD: does the chemistry term decay as the pose worsens? ---")
    frame["bin"] = pd.cut(frame.mismatch, MISMATCH_BINS, right=False)
    for level, group in frame.groupby("bin", observed=True):
        if group.pdb.nunique() < 5:
            continue
        mean, lo, hi = metrics.bootstrap(group.groupby("pdb").cost.mean().to_numpy())
        point, low, high = frames.rate(group)
        print(f"  {str(level):>12} n={len(group):>4} complexes={group.pdb.nunique():>3}  "
              f"{mean:+.4f} [{lo:+.4f},{hi:+.4f}]  "
              f"per unit {point:+.3f} [{low:+.3f},{high:+.3f}]")
    design = np.column_stack([np.ones(len(frame)), frame.mismatch.to_numpy()])
    fit = lambda rows: np.linalg.lstsq(design[rows], frame.cost.to_numpy()[rows],
                                       rcond=None)[0][1]
    draws = np.random.default_rng(0).integers(len(frame), size=(4000, len(frame)))
    sample = np.array([fit(row) for row in draws])
    print(f"  slope on mismatch {fit(np.arange(len(frame))):+.4f} "
          f"[{np.quantile(sample, 0.025):+.4f},{np.quantile(sample, 0.975):+.4f}]")
    print("  no intercept at zero mismatch is reported: see the shape diagnostics")


def perturbed_atoms(pattern):
    """One row per perturbed atom: its saliency, element and contact count."""
    frame = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(pattern))],
                      ignore_index=True)
    frame = frame[frame.min_dist_to_ligand < POCKET]
    frame = frame.assign(native_lp=np.stack(frame.log_probs.to_numpy())[
        np.arange(len(frame)), frame.native_aa])
    reference = frame[frame.arm == "reference"].set_index(["pdb_id", "row"]).native_lp
    moved = frame[frame.arm != "reference"]
    # Each atom gets its own block, so the positional pairing the other
    # analyses use is unavailable; row is the only within-complex unique key.
    assert not reference.index.duplicated().any(), "reference block is not keyed by row"
    delta = (reference.reindex(pd.MultiIndex.from_arrays(
        [moved.pdb_id, moved.row])).to_numpy() - moved.native_lp.to_numpy())
    assert not np.isnan(delta).any(), "a perturbed row has no reference"
    return moved.assign(delta=delta).groupby(["pdb_id", "arm", "atom_index"]).agg(
        saliency=("delta", "mean"), element=("atom_element", "first"),
        contacts=("dist_atom_residue", lambda d: int((d < CONTACT).sum())),
        n_heavy=("n_heavy_ligand", "first")).reset_index()


def saliency(a):
    atoms = perturbed_atoms(a.saliency)
    print(f"{len(atoms)} perturbed atoms over {atoms.pdb_id.nunique()} complexes, "
          f"{POCKET} A pocket\n")
    everything, _ = frames.table(a.results)
    pocket = everything[everything.distance < POCKET]
    whole = pocket.groupby("pdb")["dnll_C3"].mean().rename("whole")
    total = atoms[atoms.arm == "chemical"].groupby("pdb_id").saliency.sum().rename("summed")
    both = pd.concat([total, whole], axis=1).dropna()
    print(f"--- PRIMARY: additivity, {len(both)} complexes ---")
    print(f"  summed single-atom chemical saliency  {both.summed.mean():+.4f}")
    print(f"  whole-ligand C3 effect                {both.whole.mean():+.4f}")
    point, lo, hi = metrics.over_complexes(
        lambda s: float(both.loc[list(s)].summed.mean() / both.loc[list(s)].whole.mean()),
        sorted(both.index))
    verdict = ("independent" if lo <= 1.0 <= hi else
               "redundant, atoms cover for each other" if lo > 1.0 else
               "synergistic, the whole exceeds its parts")
    print(f"  ratio                                 {point:.3f} [{lo:.3f},{hi:.3f}]  "
          f"{verdict}")

    print("\n--- SECONDARY: does saliency rise with local packing? ---")
    for arm in ("chemical", "steric"):
        frame = atoms[(atoms.arm == arm) & (atoms.contacts > 0)].copy()
        # Within-complex demeaning absorbs the complex effect without 317
        # dummies; element dummies carry the rest.
        for column in ("saliency", "contacts"):
            frame[column] -= frame.groupby("pdb_id")[column].transform("mean")
        design = np.column_stack([
            frame.contacts.to_numpy(),
            pd.get_dummies(frame.element, drop_first=True).astype(float).to_numpy()])
        fit = lambda rows: np.linalg.lstsq(design[rows], frame.saliency.to_numpy()[rows],
                                           rcond=None)[0][0]
        draws = np.random.default_rng(0).integers(len(frame), size=(2000, len(frame)))
        sample = np.array([fit(row) for row in draws])
        lo, hi = np.quantile(sample, [0.025, 0.975])
        print(f"  {arm:>9} n={len(frame):>5}  contacts {fit(np.arange(len(frame))):+.5f} "
              f"[{lo:+.5f},{hi:+.5f}]"
              + ("  POSITIVE as predicted" if lo > 0 else
                 "  negative" if hi < 0 else "  not resolvable"))

    print("\n--- TERTIARY: saliency by element ---")
    for arm in ("chemical", "steric"):
        print(f"  {arm}")
        for element, group in sorted(atoms[atoms.arm == arm].groupby("element"),
                                     key=lambda kv: -len(kv[1])):
            if len(group) < 40:
                continue
            mean, lo, hi = metrics.bootstrap(
                group.groupby("pdb_id").saliency.mean().to_numpy())
            print(f"    {ELEMENTS.get(element, element):>3} atoms={len(group):>5} "
                  f"complexes={group.pdb_id.nunique():>3}  {mean:+.4f} [{lo:+.4f},{hi:+.4f}]"
                  f"  median contacts {group.contacts.median():.0f}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("shape", "decoychem", "saliency"))
    p.add_argument("--decoys", default=str(root / "decoys.parquet"))
    p.add_argument("--paired", default=str(root / "decoys_paired.parquet"))
    p.add_argument("--saliency", default=str(root / "saliency_shard*.parquet"))
    p.add_argument("--results", default=str(root / "results.parquet"))
    p.add_argument("--manifest", default=str(root / "manifest.csv"))
    p.add_argument("--ligands", default=str(root / "data/ligands.npz"))
    p.add_argument("--cutoff", type=float, default=5.0)
    args = p.parse_args()
    {"shape": shape, "decoychem": decoychem, "saliency": saliency}[args.command](args)
