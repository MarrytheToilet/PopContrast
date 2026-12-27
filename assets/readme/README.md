# Figure previews

These four PNGs are exported directly from the current manuscript PDFs. The
overview traces a prefix and its two possible completions through search and ranking. The other
figures show training frequency against average model score, paired ISD ranks,
and validation budgets. The two older benchmark previews remain available for
the [benchmark plotting workflow](../../experiments/figures/README.md).

| Preview | Manuscript input |
|:--|:--|
| [Method](overview.png) | Figure 2 · `popcontrast_overview.pdf` |
| [Item scores](frequency.png) | Figure 1 · `marginal_single_column.pdf` |
| [Recovered targets](ranks.png) | Figure 4 · `ranks.pdf` |
| [Validation floors](budgets.png) | Figure 5 · `budgets.pdf` |

GitHub renders these files directly. To refresh them after a figure change,
install the analysis requirements and run the following from the repository
root with the manuscript source bundle available locally.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/render_readme.py --figures paper/sigir2027/figures
```

The [English and Chinese diagrams](../diagrams/) show the same worked example. The English preview matches the paper. The editable TikZ diagram and its numerical checker are included in the manuscript source archive.
