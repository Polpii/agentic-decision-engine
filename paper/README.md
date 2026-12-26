# Paper

*When Does a Wrong Simulator Make Planning Worse Than Doing Nothing, and Can the Planner Tell?* A preprint that gathers
the studies of this repository on wrong simulators, registered and not, with a table of every claim
and its status. Every number comes from the committed
files in [`results/`](../results) and the plans in [`docs/`](../docs).

## Build

```bash
python paper/figures.py      # vector figures from the results (needs matplotlib)
cd paper && latexmk -pdf main.tex
```

## Submit to arXiv

arXiv compiles the source itself but does not reliably run BibTeX, so send the `.bbl`:

```bash
cd paper && zip arxiv.zip main.tex main.bbl figures/*.pdf
```

Suggested categories: cs.AI, with cs.LG as a cross-list.
