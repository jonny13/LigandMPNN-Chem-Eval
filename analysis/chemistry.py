"""The four chemistry extensions, pre-registered parts only.

    python -m analysis.chemistry frequency     does training exposure explain it?
    python -m analysis.chemistry sensitivity   does the charge result survive redefinition?
    python -m analysis.chemistry channels      which input channel carries the element?
    python -m analysis.chemistry ladder        does the model generalise down a group?

Each rule below was fixed before the data it judges existed, except where the
comment says otherwise. Everything these experiments found by *looking* --
the matched size/electronegativity pair, the direction asymmetry, the
nearest-neighbour matching and its artefact, the charge-grid re-read -- lives
in notebooks/, where the looking is visible. Nothing here was chosen after
seeing an answer.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import frames, metrics, perturb

CLASSES = ("charged", "hbond", "apolar")

# --- frequency -------------------------------------------------------------
# Pre-specified 2026-12-16, before any ligand had been counted in train.json.
# If the chemistry effect were memorisation, complexes whose ligand the model
# saw in training would show a larger chemical share than complexes whose
# ligand it never saw. Tested as seen-minus-unseen share against a band of 10%
# of the overall share: above it memorisation contributes, inside it
# generalises, below it inverted.
#
# HONESTY NOTE: the band is two-sided and tighter than the precision n=62
# affords, so "generalises" was not reachable whatever the data said. One-sided
# was the right design and was not chosen. Reported as found.
MEMORISATION_MARGIN = 0.10
MINIMUM_GROUP = 30

# --- sensitivity -----------------------------------------------------------
# Pre-specified 2026-12-17, before any alternative rule had been annotated.
# The contact-type cut orders chemical share charged > hbond > apolar.
# It survives if that ordering holds in every cell of the rule x radius grid,
# and fails if any cell inverts. Reported either way.
GRID = (("strict", "current", "loose"), ((3.5, 3.5), (4.0, 3.5), (4.5, 3.5)))

# --- channels --------------------------------------------------------------
# Pre-specified 2026-12-17, while the sweep was still running.
#
# HONESTY NOTE: a three-complex smoke test ran first to check the sweep
# executed at all, and its numbers were visible, so the DIRECTION of both
# results was known when this rule was fixed. Magnitudes and intervals were
# not. This rule is not blind and no citation of it should say otherwise.
#
# PRIMARY, redundancy: (group, period) identifies all but two of the 117
# reachable elements, so no single channel carries information the others
# lack. If the weights exploit that, each single-channel ablation costs less
# than the standing 10% margin as a share of the C1 benefit.
# SECONDARY, the steric split, with a gate: C6n must cost at least what C2-100
# costs, because permuting labels preserves the element multiset and blanking
# them does not. A C6n below C2-100 means the blanking did not reach the model.
SINGLE = ("C6-e", "C6-g", "C6-p", "C6-gp")
MARGIN = 0.10

# --- ladder ----------------------------------------------------------------
# Pre-specified 2026-12-17, before the ladder sweep ran.
# PRIMARY: a substitution down a group preserves valence and should cost less
# than one across a period, judged against 10% of that source's mean arm cost.
# SWAP-C>Si leaves the primary verdict: silicon does not occur in these ligands,
# and the xenon control already showed out-of-distribution elements are cheap
# for a reason unrelated to chemistry.
CHEMISTRY = {6: (2.55, 0.76), 7: (3.04, 0.71), 8: (3.44, 0.66), 9: (3.98, 0.57),
             14: (1.90, 1.11), 15: (2.19, 1.07), 16: (2.58, 1.05), 17: (3.16, 1.02)}
GROUP = {6: 14, 14: 14, 7: 15, 15: 15, 8: 16, 16: 16, 9: 17, 17: 17}
OUT_OF_DISTRIBUTION = ("SWAP-C>Si",)
ARMS = {"O": ("SWAP-O>S", ("SWAP-O>N", "SWAP-O>C")),
        "N": ("SWAP-N>P", ("SWAP-N>O", "SWAP-N>C")),
        "F": ("SWAP-F>Cl", ())}


def displaced(results, condition):
    """Per-complex displacement for one condition, over complexes it moved."""
    rows = pd.read_parquet(results, columns=["pdb_id", "condition",
                                             "displacement_fraction"])
    rows = rows[rows.condition == condition].groupby(
        "pdb_id").displacement_fraction.first()
    return rows[rows > 0]


def paired(pocket, left, right, keep):
    per = pocket[pocket.pdb.isin(keep)].groupby(
        "pdb")[[f"dnll_{left}", f"dnll_{right}"]].mean()
    return (per[f"dnll_{left}"] - per[f"dnll_{right}"]).dropna()


def frequency(a):
    pocket, _ = frames.table(a.results, a.contacts)
    pocket = pocket[pocket.distance < a.cutoff]
    table = pd.read_csv(a.frequency)
    assert table.pdb_id.is_unique, "frequency table is not one row per complex"
    exposure = dict(zip(table.pdb_id, table.n_train_entries))

    per = pocket.groupby("pdb")[[c for c in pocket if c.startswith("dnll_")]].mean()
    per["train"] = [exposure[p] for p in per.index]
    unseen = per.index[per.train == 0].tolist()
    seen = per.index[per.train > 0].tolist()
    print(f"{len(per)} complexes at {a.cutoff} A: {len(unseen)} unseen, {len(seen)} seen")
    print(f"GATE both groups >= {MINIMUM_GROUP}: "
          + ("PASS" if min(len(unseen), len(seen)) >= MINIMUM_GROUP else "FAIL"))

    print("\n--- chemical share by training exposure ---")
    overall, _, _ = frames.share(pocket, "C2-100")
    band = MEMORISATION_MARGIN * abs(overall)
    print(f"overall share {overall:.1%}, band +/-{band:.1%}")
    draw = lambda rows, condition, seed: (
        lambda chem, base, d: chem[d].mean(1) / base[d].mean(1))(
        per.loc[rows, f"dnll_{condition}"].to_numpy(),
        per.loc[rows, "dnll_C1"].to_numpy(),
        np.random.default_rng(seed).integers(len(rows), size=(10000, len(rows))))
    for condition in ("C2-100", "C3", "C4"):
        distributions = {}
        for label, names, seed in (("unseen", unseen, 0), ("seen", seen, 1)):
            distributions[label] = draw(names, condition, seed)
            point = (per.loc[names, f"dnll_{condition}"].mean()
                     / per.loc[names, "dnll_C1"].mean())
            lo, hi = np.quantile(distributions[label], [0.025, 0.975])
            print(f"{condition:>7} {label:>7} n={len(names):>3} "
                  f"{point:7.1%} [{lo:6.1%},{hi:6.1%}]")
        gap = distributions["seen"] - distributions["unseen"]
        lo, hi = np.quantile(gap, [0.025, 0.975])
        call = ("memorisation contributes" if lo > band else "inverted" if hi < -band
                else "generalises" if -band < lo and hi < band else "undecided")
        print(f"{'':>7} {'seen-unseen':>7} {gap.mean():+7.1%} "
              f"[{lo:+6.1%},{hi:+6.1%}]  {call}")


def sensitivity(a):
    rules, radii = GRID
    print(f"chemical share (C2-100 dNLL over C1 dNLL) at {a.cutoff} A pocket\n")
    inversions = []
    for rule in rules:
        contacts = Path(a.contacts_dir) / f"contacts_{rule}.parquet"
        for charged_radius, hbond_radius in radii:
            everything, _ = frames.table(a.results, contacts,
                                         radii=(charged_radius, hbond_radius))
            pocket = everything[everything.distance < a.cutoff]
            cells = {level: (*frames.share(group, "C2-100"), group.pdb.nunique())
                     for level, group in pocket.groupby("contact", observed=True)
                     if group.pdb.nunique() >= 3}
            ordered = [cells[k][0] for k in CLASSES if k in cells]
            if ordered != sorted(ordered, reverse=True):
                inversions.append(f"{rule} r={charged_radius}")
            print(f"{rule:>8} charged<{charged_radius} hbond<{hbond_radius}  " + "  ".join(
                f"{k} {cells[k][0]:6.1%} [{cells[k][1]:5.1%},{cells[k][2]:5.1%}] "
                f"n={cells[k][3]:>3}" if k in cells else f"{k} --" for k in CLASSES))
    print("\nGATE gradient charged > hbond > apolar in every cell:",
          "PASS" if not inversions else f"FAIL {inversions}")


def channels(a):
    everything, _ = frames.table(a.channels, a.contacts)
    pocket = everything[everything.distance < a.cutoff]
    present = frames.conditions(pocket)
    print(f"{len(pocket)} positions in {pocket.pdb.nunique()} complexes "
          f"within {a.cutoff} A\n")

    print("--- cost against C0, and share of the C1 conditioning benefit ---")
    for condition in [c for c in ("C1", "C6", "C6n", *SINGLE) if c in present]:
        mean, lo, hi = metrics.bootstrap(
            pocket.groupby("pdb")[f"dnll_{condition}"].mean().to_numpy())
        jsd = pocket.groupby("pdb")[f"jsd_{condition}"].mean().mean()
        fraction = ("" if condition == "C1" else
                    "{:7.1%} [{:6.1%},{:6.1%}]".format(*frames.share(pocket, condition)))
        print(f"{condition:>5} dNLL {mean:7.4f} [{lo:7.4f},{hi:7.4f}]  "
              f"JSD {jsd:.4f}  {fraction}")

    print("\n--- PRIMARY: is any single channel load-bearing? ---")
    print(f"margin {MARGIN:.0%} of the C1 benefit")
    for condition in [c for c in SINGLE if c in present]:
        mean, lo, hi = frames.share(pocket, condition)
        call = ("load-bearing" if lo > MARGIN else
                "not load-bearing" if hi < MARGIN else "undecided")
        print(f"{condition:>5} {mean:7.1%} [{lo:6.1%},{hi:6.1%}]  {call}")

    print("\n--- SECONDARY: the steric split, from C6n ---")
    chemistry, lo, hi = frames.share(pocket, "C6n")
    print(f"  chemistry (C6n-C0) {chemistry:7.1%} [{lo:6.1%},{hi:6.1%}] of the benefit")
    print(f"  occupancy (C1-C6n) {1 - chemistry:7.1%} by difference")
    for condition in ("C6", "C6n"):
        difference = (pocket.groupby("pdb")[f"dnll_{condition}"].mean()
                      - pocket.groupby("pdb")["dnll_C1"].mean())
        mean, lo, hi = metrics.bootstrap(difference.to_numpy())
        print(f"  {condition} minus C1 {mean:+7.4f} [{lo:+7.4f},{hi:+7.4f}]  "
              f"{(difference > 0).mean():.1%} of complexes worse than hiding the ligand")

    print("\n--- GATE: C6n costs at least what C2-100 costs ---")
    # Both tables select positions the same way from the same manifest, so the
    # per-complex means line up on pdb id without a positional join.
    main, _ = frames.table(a.results, a.contacts)
    reference = main[main.distance < a.cutoff].groupby("pdb")["dnll_C2-100"].mean()
    blanked = pocket.groupby("pdb")["dnll_C6n"].mean()
    shared = reference.index.intersection(blanked.index)
    mean, lo, hi = metrics.bootstrap(
        (blanked.loc[shared] - reference.loc[shared]).to_numpy())
    print(f"  C6n - C2-100 {mean:+.4f} [{lo:+.4f},{hi:+.4f}] over {len(shared)} complexes")
    print("  GATE:", "PASS" if lo > 0 else "FAIL -- blanking reached less than permuting")


def ladder(a):
    everything, _ = frames.table(a.ladder, a.contacts_strict)
    pocket = everything[everything.distance < a.cutoff]
    names = [c for c in frames.conditions(pocket) if c.startswith("SWAP-")]
    movable = {n: set(displaced(a.ladder, n).index) for n in names}
    print(f"{len(pocket)} positions in {pocket.pdb.nunique()} complexes "
          f"within {a.cutoff} A\n")

    print("--- cost of each substitution, over the complexes it moves ---")
    rows = {}
    for name in names:
        keep = movable[name]
        per = pocket[pocket.pdb.isin(keep)].groupby("pdb")[f"dnll_{name}"].mean()
        amount = displaced(a.ladder, name).loc[sorted(keep)].mean()
        mean, lo, hi = metrics.bootstrap(per.to_numpy())
        source, target = perturb.LADDER[name]
        rows[name] = (mean, amount, source, target, len(keep))
        tag = "same group" if GROUP[source] == GROUP[target] else "same period"
        flag = "  OOD" if name in OUT_OF_DISTRIBUTION else ""
        print(f"{name:>10} {tag:>11} n={len(keep):>3} displaced {amount:.3f}  "
              f"dNLL {mean:.4f} [{lo:.4f},{hi:.4f}]  "
              f"per unit {mean / amount:.3f}{flag}")

    print("\n--- PRIMARY: is a substitution down a group cheaper? ---")
    for group_arm, period_arms in ARMS.values():
        if group_arm not in rows:
            continue
        band = MARGIN * np.mean([rows[n][0] for n in (group_arm, *period_arms)
                                 if n in rows])
        for other in period_arms:
            difference = paired(pocket, group_arm, other,
                                movable[group_arm] & movable[other])
            mean, lo, hi = metrics.bootstrap(difference.to_numpy())
            call = ("group cheaper" if hi < -band else
                    "group costlier" if lo > band else
                    "no group effect" if -band < lo and hi < band else "undecided")
            print(f"  {group_arm} - {other:>9} n={len(difference):>3} "
                  f"{mean:+.4f} [{lo:+.4f},{hi:+.4f}]  band {band:.4f}  {call}")

    print("\n--- SECONDARY: does cost track chemical distance? ---")
    usable = [n for n in names if n not in OUT_OF_DISTRIBUTION]
    design = np.array([[1.0,
                        abs(CHEMISTRY[rows[n][2]][0] - CHEMISTRY[rows[n][3]][0]),
                        abs(CHEMISTRY[rows[n][2]][1] - CHEMISTRY[rows[n][3]][1]),
                        float(GROUP[rows[n][2]] == GROUP[rows[n][3]])] for n in usable])
    rates = np.array([rows[n][0] / rows[n][1] for n in usable])
    for label, value in zip(("intercept", "d electronegativity", "d radius",
                             "same group"),
                            np.linalg.lstsq(design, rates, rcond=None)[0]):
        print(f"  {label:>20} {value:+.4f}")
    print(f"  n={len(usable)} substitutions, {len(usable) - 4} residual df -- "
          "a description of the ladder, not an inference")
    print("\nsame group and d radius are nearly collinear across these ten "
          "substitutions,\nso this fit cannot separate them; the O>S/O>C pair above can")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("frequency", "sensitivity", "channels", "ladder"))
    p.add_argument("--results", default=str(root / "results.parquet"))
    p.add_argument("--channels", default=str(root / "channels.parquet"))
    p.add_argument("--ladder", default=str(root / "ladder.parquet"))
    p.add_argument("--contacts", default=str(root / "contacts.parquet"))
    p.add_argument("--contacts_strict", default=str(root / "contacts_strict.parquet"))
    p.add_argument("--contacts_dir", default=str(root))
    p.add_argument("--frequency", default=str(root / "data/ligand_frequency.csv"))
    p.add_argument("--cutoff", type=float, default=5.0)
    args = p.parse_args()
    {"frequency": frequency, "sensitivity": sensitivity,
     "channels": channels, "ladder": ladder}[args.command](args)
