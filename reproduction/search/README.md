# Reproducing the search results

Run the following from the project root with Python 3.10 or newer. The checks use the standard library and keep the input files unchanged.

~~~bash
python3 -B -m reproduction.search
~~~

The last line should read “Verified Table 4 (both panels) and Table 5.” To inspect the popularity breakdown alone, run the following command.

~~~bash
python3 -B reproduction/search/analysis/prefix/code/retention.py
~~~

| Result | What the check uses | Output to compare |
| --- | --- | --- |
| Table 4, pruning at width 20 | [TIGER histograms](analysis/prefix/retention.csv) and [95 policy summaries](analysis/prefix/results.csv) | [Top panel](tables/prefix.tex) |
| Table 4, changing beam width | [Joint outcomes](analysis/locked/joint_outcomes.csv), [validation counts](analysis/locked/validation.csv) and [paired hits](analysis/locked/locked.csv) | [Bottom panel](tables/coverage.tex) |
| Table 5, transfer | [TIGER totals](analysis/prefix/total.csv), [Qwen request counts](analysis/qwen/paired.csv) and [precision check](analysis/qwen/ieee/paired.csv) | [Transfer table](tables/transfer.tex) |
| Search budget | [45 allocations](analysis/prefix/allocations.csv) at 40 non-root decoder rows | Printed comparison for each schedule |

## What the counts mean

The original Beauty, Sports and Toys checkpoints contribute 7,000 requests each. Two additional Beauty runs reuse those users and stay out of the pooled totals. For each request the exhaustive ranker selects ten items. A retained entry is one of those items that also appears in the beam's top ten, regardless of position. A next-item hit requires the user's held-out item to appear in that list.

With the geometric reference the exhaustive top ten contain 54,782 tail entries and 155,218 head entries. Forecasting retains 51,762 and 150,331, respectively. Summing these matches and dividing by 210,000 gives 96.23% overlap. The [histogram definition](analysis/prefix/reproduce.md#how-to-read-table-4) explains pooling and the distinction from next-item recall.

## From model scores to recommendations

The [TIGER protocol](analysis/prefix/reproduce.md) covers caching, beam selection, tie rules and the three original cohorts. Inspect the [prefix reductions](analysis/prefix/code/prefix_select.py), [finite decoder](analysis/prefix/code/finite.py) and [list replay](analysis/prefix/code/replay.py). The [Qwen protocol](analysis/qwen/protocol.md) covers the separate Beauty sample and includes commands for [full-catalog scoring](analysis/qwen/score.py) and [evaluation](analysis/qwen/evaluate.py).

The offline checks reconstruct the published statistics from grouped or anonymous counts. Generating new scores requires the matching datasets, checkpoints and archived splits, plus a CUDA device. This release excludes raw user histories, external user identifiers, model weights and full-catalog score matrices. [Fingerprints](analysis/locked/provenance.json) identify the TIGER inputs. The original three training seeds were unrecorded. Fresh training can produce different counts.
