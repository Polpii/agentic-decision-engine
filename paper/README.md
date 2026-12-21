# Paper

*Search Before Models: What Language Agents Add to Decisions About Cascading Failures.* A short
preprint that gathers the six studies of this repository. Every number comes from the committed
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
