# Reproduction path, roughly in dependency order. The sweeps need a GPU and
# about six GPU-hours between them; everything downstream of them is CPU work
# on the parquets they write.
#
#   make figures     redraw the paper's figures from the tracked CSVs
#   make sweeps      rerun the scoring (GPU, ~6 h)
#   make all         both, from nothing

PYTHON ?= python
LMPNN ?= ../LigandMPNN
CHECKPOINT ?= $(LMPNN)/model_params/ligandmpnn_v_32_010_25.pt
SHARDS ?= 4

.PHONY: all data sweeps extras analysis figures checks clean

all: data sweeps extras analysis figures

## --- inputs -------------------------------------------------------------

data: manifest.csv

data/structures:
	$(PYTHON) data/fetch.py --ids data/test_small_molecule.json --convention asu
	$(PYTHON) data/fetch.py --ids data/test_metal.json --convention asu

manifest.csv: data/structures data/select.py
	$(PYTHON) data/select.py --ids data/test_small_molecule.json

## --- scoring, the expensive part ----------------------------------------

sweeps: results.parquet contacts.parquet decoys.parquet saliency_shard0.parquet

results.parquet: manifest.csv
	$(PYTHON) -m run.sweep --checkpoint $(CHECKPOINT)

# The charge grid reads contacts_<rule>.parquet for each of its three rules, so
# the published rule is written under its own name as well as the default one.
contacts.parquet: manifest.csv
	$(PYTHON) -m run.annotate
	$(PYTHON) -m run.annotate --rule current --out contacts_current.parquet
	$(PYTHON) -m run.annotate --rule strict  --out contacts_strict.parquet
	$(PYTHON) -m run.annotate --rule loose   --out contacts_loose.parquet

decoys.parquet: manifest.csv
	$(PYTHON) -m run.decoysweep --checkpoint $(CHECKPOINT)

# One shard per GPU. The target names the first; the recipe launches all of them.
saliency_shard0.parquet: manifest.csv
	for i in $$(seq 0 $$(($(SHARDS) - 1))); do \
	    $(PYTHON) -m run.saliency --device cuda:$$i --shard $$i --shards $(SHARDS) \
	        --out saliency_shard$$i.parquet & \
	done; wait

## --- the extensions, each its own sweep ---------------------------------

extras: channels.parquet ladder.parquet decoys_paired.parquet

channels.parquet: manifest.csv
	$(PYTHON) -m run.sweep --conditions C0 C1 C6 C6n C6-e C6-g C6-p C6-gp \
	    --out channels.parquet
	$(PYTHON) -m run.sweep --conditions C0 C6-eg C6-ep --out channels_lattice.parquet

# The arm names carry a '>', so they are quoted here rather than left for a
# reader's shell to redirect into a file called S.
ladder.parquet: manifest.csv
	$(PYTHON) -m run.sweep --out ladder.parquet --conditions C0 \
	    $(shell $(PYTHON) -c \
	        "from src import perturb; print(' '.join(repr(n) for n in perturb.LADDER))")

decoys_paired.parquet: manifest.csv
	$(PYTHON) -m run.decoysweep --count 5 --out decoys_paired.parquet

## --- reading the tables -------------------------------------------------

analysis:
	$(PYTHON) -m analysis.core summary
	$(PYTHON) -m analysis.core strata
	$(PYTHON) -m analysis.chemistry frequency
	$(PYTHON) -m analysis.chemistry sensitivity
	$(PYTHON) -m analysis.chemistry channels
	$(PYTHON) -m analysis.chemistry ladder
	$(PYTHON) -m analysis.atoms shape
	$(PYTHON) -m analysis.atoms decoychem
	$(PYTHON) -m analysis.atoms saliency

# figures/data/*.csv are tracked, so this target runs without the parquets.
figures:
	jupyter nbconvert --execute --inplace notebooks/02-figures.ipynb

checks:
	jupyter nbconvert --execute --inplace notebooks/01-gates.ipynb

clean:
	rm -f *.parquet
