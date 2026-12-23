# Occupancy or chemistry: an inference-time test of ligand conditioning in LigandMPNN

Code for the paper. LigandMPNN gains about 13 points of sequence recovery near
small molecules, and its authors read a train-time ablation as evidence that
the network infers element identity from ligand geometry. A train-time
ablation cannot separate a model that rebuilds chemistry from one that never
used it, so this tests the question at inference time on the released weights:
permute the element labels, hold the coordinates fixed, and measure what the
model loses.

Headline: at least 20.9% [17.7, 24.0] of the conditioning benefit is chemical,
the cost rises at 0.237 nats per unit of element displacement [0.197, 0.277],
and that sensitivity is 65.3% of the benefit at charged contacts against 12.1%
at nonpolar ones.

## The one thing to know about the code

Ligand conditioning is three tensors and nothing else: coordinates `Y`, an
element index `Y_t` into LigandMPNN's 114-entry table, and a mask `Y_m`. No
bonds, no formal charges, no atom names, no ligand identity, and hydrogens
dropped. Every perturbation is therefore a pure function

```
(Y, Y_t, Y_m) -> (Y, Y_t, Y_m)
```

applied to the parsed tensors, between `parse_PDB` and `featurize`. Never to
the PDB file: ProDy re-infers elements from atom names when the element column
is blank, so editing the file would silently discard the change and produce a
confident null. `src/perturb.py` holds the conditions and asserts after every
one of them that `Y` is bitwise unchanged.

## Setup

LigandMPNN is vendored beside this repository and imported, never forked.

```
conda env create -f env.yml && conda activate lmpnn
git clone https://github.com/dauparas/LigandMPNN ../LigandMPNN
bash ../LigandMPNN/get_model_params.sh ../LigandMPNN/model_params
```

On Perlmutter the working environment was a venv layered on an existing torch
module: `python -m venv --system-site-packages ../.venv-lmpnn && \
../.venv-lmpnn/bin/pip install prody rdkit`. `env.yml` is the portable spec.

## Reproducing

```
make figures            # redraw Figures 2-4 from the tracked CSVs, no GPU
make checks             # re-execute the viability checks
make all                # everything, from nothing, about 6 GPU-hours
```

`make figures` is the cheap path and the one to start with. The scored tables
are about 260 MB and are not in the repository; the small per-figure CSVs they
reduce to are, under `figures/data/`, so every panel redraws from a clone.

| want | run |
|---|---|
| the paper's figures | `make figures` |
| every printed statistic | `make analysis` |
| the scoring itself | `make sweeps extras` (GPU) |

## Conditions

`C0` is the reference and every cost is measured against it. Shares are
quoted against `C1`, the cost of hiding the ligand entirely, 0.5935 nats.

| id | what changes | where |
|---|---|---|
| `C0` | unmodified model, true ligand | `perturb.true_ligand` |
| `C1` | ligand hidden, same weights | `perturb.remove_ligand` |
| `C2-25/50/100` | element permutation, graded | `perturb.permute_elements` |
| `C3` | every element to carbon | `perturb.set_element` |
| `C4` | every element to xenon | `perturb.set_element` |
| `C5` | posed decoy ligand | `run/decoysweep.py` |
| `C6` | element identity blanked in the weights | `src/channels.py` |

Four more are run and reported but are not in the paper's table. `PMPNN` is
ProteinMPNN on the same pockets, kept for continuity with the published
13-point figure and never used as a baseline, since it has 48 edges to
LigandMPNN's 32 and is not weight-matched. `C2-NOS` permutes within N/O/S
only, a displacement-matched partner for `C2-25`. `C6n` sets the element index
to the table's null entry rather than masking the weights, and `C6-e`, `C6-g`,
`C6-p`, `C6-gp`, `C6-eg`, `C6-ep` mask the proper subsets of the element
pathway, the suffix naming what is masked. `C5-perm` permutes an already-posed
decoy. The eleven `SWAP-X>Y` conditions are the directed element substitutions
of the isosteric ladder.

## Layout

```
data/      target-ligand selection, structure download, pinned caches
src/       the model-facing layer: perturbations, scoring, contacts, decoys
run/       the sweeps, one per GPU job, each writing a parquet
analysis/  pre-registered readings of those parquets
notebooks/ the viability checks, and the figures
figures/   the paper's figures and the small tables behind them
```

Tracked data comes to about 7 MB:

| file | what it is |
|---|---|
| `manifest.csv` | the 317 complexes and their chosen target ligands |
| `data/components/`, `data/entries/` | pinned component and entry harvests |
| `data/ligand_frequency.csv` | training-set appearances per target ligand |
| `figures/data/*.csv` | the eight tables the figure notebook draws from |

`analysis/` holds only rules fixed before the data they judge existed, so a
reader can check a pre-registration against the code that ran it. Everything
chosen after seeing a result lives in `notebooks/`, each page headed by a note
saying so. If an analysis is in a notebook, it was chosen with knowledge of the
data and should be read that way.

| notebook | what it holds |
|---|---|
| `01-gates` | the four viability checks and the two pass rules, re-executed |
| `02-figures` | Figures 2-4 and two supplementary cuts |

Stored notebook outputs show their last run; re-execute to check the code still
works rather than trusting the green cells.

## Decisions that a reader should be able to check

### Scoring regime

`single_aa_score`'s `use_sequence` flag is inverted relative to its name.
`use_sequence=1` ranks the scored position first, so it sees backbone and
ligand but no sequence context; `use_sequence=0` ranks it last, so it sees
every other native residue. Only the first is seed-invariant, 0.0 against 0.41
nats across seeds, which is what makes it decoding-order-free and removes any
need to average over orders. It is the project's primary regime.

Scoring is restricted to the loop over positions within 12 Å, and this is
lossless rather than approximate: `single_aa_score` recomputes all L positions
on every iteration and keeps only `log_probs[:, idx, :]`. `notebooks/01-gates`
asserts bit-for-bit equality against the unmodified method.

### Assembly and cutoff

Asymmetric unit, 5 Å pocket, macro-averaged over complexes, T=0.1, one design
per structure. Design-mode recovery lands at 0.6402 against the published
0.633, the closest grid point rather than an exact reproduction:

| cutoff | n | macro | micro |
|---|---|---|---|
| 4 Å | 314 | 0.6709 | 0.6681 |
| 5 Å | 317 | 0.6402 | 0.6288 |
| 6 Å | 317 | 0.6229 | 0.6143 |
| 8 Å | 317 | 0.6116 | 0.6016 |
| 10 Å | 317 | 0.5865 | 0.5804 |

The biological-assembly arm was not evaluated. RCSB `.pdb1` files encode
symmetry copies as MODEL records sharing one chain id, which ProDy reads as an
NMR-style ensemble, and for some entries (`1a28`) the assembly is a subset of
the asymmetric unit. A real comparison needs BIOMT expansion with chain
renaming, which `parse_PDB` does not expose. Every measurement downstream is
paired across conditions on the same structure, so the convention shifts
absolute recovery but largely cancels.

### Target selection

`parse_PDB` selects `"not protein and not water"`, which sweeps in glycerol,
sulfate, PEG and every other crystallisation additive alongside the ligand.
The target is the largest non-additive hetero residue with at least six heavy
atoms, ties to lowest chain then lowest residue number. Every non-target
hetero atom is masked in every condition, so conditions differ only in the
target ligand. `manifest.csv` covers 317 of 317 complexes with zero drops; ten
random rows were checked by hand against the deposited HETNAM records.

The metal set is excluded from the manifest and needs its own rule: a metal
ion is one heavy atom, so the six-atom floor drops 37 of 83, and for the 45
that survive the chosen target is an incidental organic rather than the metal.
The carbon-substitution control scores metals with no target selection at all,
which is the behaviour to keep until this is decided.

### Contact types

Hydrogen bonds are read off heavy-atom geometry, because `parse_PDB` drops
every hydrogen and donor and acceptor are therefore indistinguishable: any
protein N or O within 3.5 Å of a ligand N or O. Charge is not in the structure
at all, so it comes from the chemical component dictionary, with ionisation at
pH 7 decided by substructure match rather than by the dictionary's own formal
charges, which describe an idealised neutral form in which ATP's phosphates
are recorded uncharged. A residue within 4 Å of an ionised ligand atom is
`charged`, one that is only hydrogen-bonded is `hbond`, the rest `apolar`. 316
of 317 complexes annotate; `3zze`'s component draws a carbon with five bonds.

The labels come from native side-chain positions the model never sees in this
regime, which is what makes them an independent stratifier and also an
assumption.

### Pinned caches

`data/components/` and `data/entries/` are tracked on purpose. The chemical
component dictionary is remediated over time and RCSB's entry list grows with
every deposition, so the charge assignment and the training-exposure counts
are only reproducible against a pinned harvest.

### Pre-specified decision record

Fixed before the measurements they govern, and not revised afterwards. The
rule lives in code so it can be checked rather than trusted.

| decision | value | where |
|---|---|---|
| equivalence margin | 0.0207 recovery, 0.0593 nats, a tenth of the C1 to C0 gap | `metrics.EQUIVALENCE_MARGIN` |
| C2 rung contract | within one atom of target, but never zero while a swap exists | `perturb.permute_elements` |
| distance gate | no successive distance bin may rise, tested paired over complexes | `analysis.core.distance_profile` |
| contact rule | polar-minus-apolar ΔNLL, read from the nearest bin, against a 10% band | `analysis.core.CONCENTRATION_MARGIN` |
| decoy spread gate | mean per-complex mismatch range at least 0.15 | `analysis.atoms.SPREAD` |
| decoy clash rule | no closer to backbone or CB than the real ligand is in that pocket | `run.decoysweep.sweep` |
| memorisation band | seen-minus-unseen chemical share, against 10% of the overall share | `analysis.chemistry.MEMORISATION_MARGIN` |
| charge sensitivity gate | charged > hbond > apolar in all nine rule × radius cells | `analysis.chemistry.GRID` |
| channel redundancy rule | a single channel is load-bearing only above a 10% share | `analysis.chemistry.MARGIN` |
| ladder band | same-group minus same-period, against 10% of that source's mean arm cost | `analysis.chemistry.MARGIN` |
| ladder exclusion | `SWAP-C>Si` is out of distribution and leaves the primary verdict | `analysis.chemistry.OUT_OF_DISTRIBUTION` |
| saliency additivity | summed single-atom effect against whole-ligand C3; 1.0 means independent | `run/saliency.py` header |
| saliency gating sign | the contact-count coefficient is committed positive before fitting | `run/saliency.py` header |
| contact count is a covariate | never a denominator, or the gating test is biased towards zero | `analysis.atoms.saliency` |

Two gates do not pass, and are reported as failing rather than re-posed. The
charge sensitivity gate fails in 2 of 9 cells. The ladder's primary contrast
was refuted and is confounded by a group/size collinearity of 0.986; the
matched pair within the oxygen arm that breaks it is printed by
`python -m analysis.chemistry ladder`.

Two rules were not fixed blind, and say so. The pass rule comparing C0 to
design-mode recovery was written after its offset had been seen once, when the
check as originally posed failed and had to be re-posed on a like-for-like
baseline. The channel redundancy rule is also not blind: a three-complex smoke
test ran first to check the sweep executed at all, and its numbers were
visible, so the direction of that result was known when the rule was fixed.
Every other rule above was fixed before its numbers existed.

## Known gaps

- `5l70` has no PDB-format file at RCSB.
- Three complexes have no residue within 4 Å of any hetero atom, so the
  tightest distance bin drops them.
- LigandMPNN's element list contains the typo `"Mb"` where `"Mo"` belongs, so
  molybdenum maps to index 0 and is masked out of the conditioning entirely.
  This is a bug in the released code; it is not fixed here, and `3k7r` is
  excluded from the metal control because of it.
- `figures/data/*.csv` and `data/ligand_frequency.csv` are tracked inputs that sit
  outside the reproduction path. The figures and the memorisation statistic
  read them; `make all` will not rebuild them.
