# Paper

*When Does a Wrong Simulator Make Planning Worse Than Doing Nothing, and Can the Planner Tell?* A preprint that gathers
the studies of this repository on wrong simulators, registered and not, with a table of every claim
and its status. Every number comes from the committed
files in [`results/`](../results) and the plans in [`docs/`](../docs).

## Build

The paper uses the style of *Transactions on Machine Learning Research* (`tmlr.sty`, `tmlr.bst`).

```bash
python paper/figures.py           # vector figures from the results (needs matplotlib)
cd paper && latexmk -pdf main.tex # named preprint
latexmk -pdf submission.tex       # anonymous version for review
python anonymize.py               # anonymous copy of the code: paper/supplementary.zip
```

`submission.tex` only switches `main.tex` to its anonymous form: no author, no link to this
repository. `anonymize.py` archives the committed tree, drops files that are not part of the code, and
replaces the names and links it knows; it fails if any of them remain.
