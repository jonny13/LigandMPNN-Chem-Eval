"""The parquet-to-paired-table layer every analysis shares.

Conditions are paired by the parquet's natural row order, which every sweep
writes identically per condition. It is NOT a join on
(pdb_id, chain, residue_index): parse_PDB drops insertion codes, so 25 rows
across 13 complexes collide on that triple and a merge would fan out. The
assertions here pin the alignment rather than trusting it.

Every interval resamples complexes, never residues.

Writes nothing.
"""

import numpy as np
import pandas as pd
import torch

from src import metrics

BINS = (0.0, 4.0, 6.0, 8.0, 10.0, 12.0)
POLAR = ("charged", "hbond")


def table(results, contacts=None, radii=None):
    """One row per residue out to 12 A: its stratum, and each condition's cost
    against C0. contacts, when given, adds contact_type and restricts to the
    complexes it annotates; radii reclassifies it at other cutoffs.

    `results` is a parquet path, or an already-loaded frame when the conditions
    wanted were swept into more than one file."""
    scored = results if hasattr(results, "columns") else pd.read_parquet(results)
    wide = {c: g.reset_index(drop=True)
            for c, g in scored.groupby("condition", sort=False)}
    reference = wide["C0"]
    key = ["pdb_id", "chain", "residue_index", "native_aa"]
    for condition, frame in wide.items():
        assert frame[key].equals(reference[key]), f"{condition} rows are misaligned"

    keep = np.ones(len(reference), dtype=bool)
    contact = None
    if contacts is not None:
        annotation = pd.read_parquet(contacts)
        annotation = annotation[annotation.pdb_id.isin(reference.pdb_id.unique())]
        annotation = annotation.reset_index(drop=True)
        keep = reference.pdb_id.isin(annotation.pdb_id.unique()).values
        scored = reference[keep].reset_index(drop=True)
        assert annotation[["pdb_id", "chain", "residue_index"]].equals(
            scored[["pdb_id", "chain", "residue_index"]]), "contacts misaligned"
        if radii is not None:
            from src import complex as cx
            annotation["contact_type"] = cx.contact_type(
                annotation.dist_charged.values, annotation.dist_hbond.values, *radii)
        contact = annotation.contact_type.values

    native = torch.tensor(reference.native_aa.values[keep])[:, None].long()
    log_probs = {c: torch.tensor(np.stack(g.log_probs.values[keep]), dtype=torch.float64)
                 for c, g in wide.items()}
    truth = log_probs["C0"]
    distance = reference.min_dist_to_ligand.values[keep]
    out = pd.DataFrame({"pdb": reference.pdb_id.values[keep], "distance": distance,
                        "bin": pd.cut(distance, BINS, right=False)})
    if contact is not None:
        out["contact"] = contact
    hit = lambda t: (t.argmax(-1) == native.squeeze(-1)).double().numpy()
    for condition, lp in log_probs.items():
        out["dnll_" + condition] = (
            truth.gather(-1, native) - lp.gather(-1, native)).squeeze(-1).numpy()
        out["jsd_" + condition] = metrics.jensen_shannon(lp, truth).numpy()
        out["drec_" + condition] = hit(truth) - hit(lp)
    displacement = {c: g.groupby("pdb_id").displacement_fraction.first()
                    for c, g in wide.items()}
    return out, displacement


def conditions(frame):
    """The conditions a table carries, in the order they were scored."""
    return [c[5:] for c in frame.columns if c.startswith("dnll_")]


def by_stratum(frame, column, stratum):
    """Per-complex mean of one column within each level of a stratum."""
    return {level: g.groupby("pdb")[column].mean()
            for level, g in frame.groupby(stratum, observed=True)}


def contrast(frame, column, inside, stratum="contact"):
    """Per-complex (inside - outside) difference, over complexes holding both."""
    means = frame.groupby(["pdb", frame[stratum].isin(inside)],
                          observed=True)[column].mean().unstack()
    if True not in means or False not in means:
        return pd.Series(dtype=float)
    return (means[True] - means[False]).dropna()


def interval(values, resamples=10000):
    return metrics.bootstrap(np.asarray(values, dtype=float), resamples=resamples)


def cell(values):
    mean, lo, hi = interval(values)
    return f"{mean:+.4f} [{lo:+.4f},{hi:+.4f}]"


def share(frame, condition, baseline="C1"):
    """How much of the whole conditioning benefit this condition accounts for.

    A ratio of two means rather than a mean of ratios: a complex whose benefit
    is near zero would otherwise dominate through its denominator.
    """
    per = frame.groupby("pdb")[[f"dnll_{condition}", f"dnll_{baseline}"]].mean()
    ratio = lambda sample: float(
        per.loc[sample].iloc[:, 0].mean() / per.loc[sample].iloc[:, 1].mean())
    return metrics.over_complexes(ratio, sorted(per.index))


def rate(frame, cost="cost", unit="displacement"):
    """A cost divided by how much was displaced, bootstrapped over complexes."""
    per = lambda sample: float(frame[frame.pdb.isin(set(sample))][cost].mean()
                               / frame[frame.pdb.isin(set(sample))][unit].mean())
    return metrics.over_complexes(per, sorted(frame.pdb.unique()))
