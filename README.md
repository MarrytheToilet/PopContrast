<h1 align="center">PopContrast</h1>

<p align="center">
  <strong>A Miss Is as Good as a Mile: Aligning Beam Search with Long-Tail Ranking in Generative Recommendation</strong>
</p>

<p align="center">
  <a href="#quick-reproduction"><b>Quick reproduction</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#full-reproduction"><b>Full reproduction</b></a> &nbsp;·&nbsp;
  <a href="reproduction/search/README.md">Tables 4–5</a> &nbsp;·&nbsp;
  <a href="reproduction/README.md">Experiment guide</a> &nbsp;·&nbsp;
  <a href="https://anonymous.4open.science/r/PopContrast/">Anonymous code</a>
</p>

<p align="center">
  <a href="#quick-reproduction"><img alt="Replay with Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-387BB6?style=flat-square"></a>
  <a href="reproduction/data"><img alt="CPU replay with zero dependencies" src="https://img.shields.io/badge/CPU_replay-standard_library-407E81?style=flat-square"></a>
  <a href="#results"><img alt="10 fixed-candidate settings" src="https://img.shields.io/badge/Fixed_candidates-10_settings-C94B7B?style=flat-square"></a>
  <a href="#what-changes-when-search-finds-more-items"><img alt="974 retrieved tail targets" src="https://img.shields.io/badge/ISD-974_targets-785D9C?style=flat-square"></a>
</p>

A store can rerank candidates to promote long-tail products. What if beam search has already discarded the path to the product a shopper wants? **PopContrast** uses the same training histories to calibrate completed items and estimate the best score reachable from each unfinished path.

<p align="center">
  <a href="assets/diagrams/popcontrast_overview.pdf"><img src="assets/readme/overview.png" width="100%" alt="A width-two beam would drop prefix v. Forecasting saves it. Once both items are complete, calibration puts headphones B ahead of book C."></a>
</p>

[Vector figure](assets/diagrams/popcontrast_overview.pdf) · [中文主图](assets/diagrams/popcontrast_overview_zh.pdf)

**The final ranking changes which paths matter.** In 21,000 TIGER requests, 98.1% of missing top-ten entries disappear at step one under the generator's ranking. With geometric calibration, 56.2% of losses occur later. At width 20, using the final ranking to guide search raises top-ten overlap from **90.92% to 96.23%**. Long-tail hits rise from **215 to 231** and head hits fall from 795 to 767.

### How closely does the beam reproduce the final ranking?

For each request we score the full catalog. Overlap measures how many of those top ten items also appear in the beam's final ten. The three columns progressively move calibration into search. All use the same beam width and geometric reference within a row.

| Generator and requests | Rerank after search | Calibrate the last cut | Also forecast prefixes |
|:--|--:|--:|--:|
| TIGER · Beauty, Sports, Toys · 21,000 | 90.92% | 92.39% | **96.23%** |
| Qwen2.5-1.5B · Beauty · 512 | 92.46% | 93.20% | **97.05%** |

Across five TIGER checkpoints and three references, the full method improves both overlap and long-tail hits over post-search reranking in all 15 comparisons. The two extra Beauty runs reuse the same test users. Compared with calibrating the last cut alone, forecasting improves overlap in all 15, while long-tail hits rise in five, tie in three and fall in seven. On Qwen, forecasting improves overlap under all three references. With the geometric reference the same five long-tail targets remain hits.

### Which items return to the top ten?

The exhaustive lists for the 21,000 TIGER requests contain **54,782 long-tail entries** and **155,218 head entries** under geometric calibration. Retention counts the entries the beam also displays. A hit counts the shopper's actual next item. We hold the validation weights and beam width (20) fixed.

| Search policy | Tail retained | Head retained | All retained | Exact sets | Tail hits | Head hits |
|:--|--:|--:|--:|--:|--:|--:|
| Rerank after search | 88.10% | 91.92% | 90.92% | 11,783 | 215 | 795 |
| Calibrate the last cut | 92.07% | 92.50% | 92.39% | 12,895 | 226 | 777 |
| Normalize prefixes directly | **95.33%** | 93.62% | 94.06% | 14,629 | 230 | 769 |
| **Forecast the best completion** | 94.49% | **96.85%** | **96.23%** | **16,510** | **231** | 767 |

Calibrating the last cut recovers 2,178 tail and 900 head entries on net. Forecasting earlier recovers another 1,322 tail and 6,761 head entries. Direct normalization retains the most tail entries. Forecasting matches the complete set of ten items for 1,881 more requests than direct normalization, with one extra tail hit.

## Quick reproduction

Use Python 3.10 or newer at the repository root. Both commands run offline with the standard library.

~~~bash
# Tables 4 and 5, including the popularity breakdown above
python -m reproduction.search

# Fixed candidates and rank fusion
python -m reproduction.quick --check
~~~

The [search replay](reproduction/search/README.md) checks 95 TIGER policy summaries, 45 search allocations, 270 paired comparisons and both Qwen passes (512 requests and a 32-request precision check). It regenerates and verifies the contents of both panels of Table 4 and Table 5 in memory. [Inspect the histograms](reproduction/search/analysis/prefix/retention.csv) or [read the GPU protocol](reproduction/search/analysis/qwen/protocol.md).

The second command selects the geometric correction strength on validation data and verifies the two [fixed-candidate and rank fusion tables](#results) below. It also recounts which of the 974 retrieved tail targets crossed the cutoff under item-supported decoding (ISD).

```text
Tail recall improved in 9 of 10
ISD tail hits: 71 gained, 15 lost, net +56
Newly retrieved, ranks 11-15: 51/126 recovered
Newly retrieved, ranks 16+: 14/105 recovered
```

The [included inputs](reproduction/data) contain aggregate hit counts and anonymous ranks. The command writes `fixed.csv`, `search.csv` and `rank_bands.csv` to `outputs/quick/`. To generate fresh model predictions, see [Full reproduction](#full-reproduction).

## How it works

A generative recommender predicts a short sequence of tokens that identifies an item. Beam search produces candidates, and the model ranks them by the log probability of each complete sequence.

**Why use an item-specific reference?** Items that appear equally often in training can receive very different scores. The vertical spread in each panel shows how much the model's typical score varies at a fixed frequency.

<p align="center">
  <a href="assets/readme/frequency.png"><img src="assets/readme/frequency.png" width="76%" alt="Mean item log scores across 512 histories rise with training frequency but vary at equal counts on Beauty, Sports and Toys."></a>
</p>

1. **Calibrate completed items.** Average each item's log scores on shared training histories and standardize across the catalog. Subtract the scaled reference from the raw score. Choose the scale on validation users to maximize tail Recall@10 while retaining at least 95% of overall Recall@10.
2. **Forecast the best completion.** For each prefix, take the best calibrated descendant score on each training history and subtract the prefix score. Average these differences. In the figure, B wins once and C twice. The mean gap is −0.7.
3. **Prune and rank.** Add this offset only when comparing unfinished paths. Prefix v moves from third to second. Carry the raw log score into the next step. At the last cut, use the calibrated item score. The headphones (B) now beat the book (C) by 0.10.

For a fixed candidate pool, only the item correction is needed.

```python
import numpy as np

# log_scores has shape [sampled histories, catalog items].
mean = log_scores.mean(axis=0, dtype="float64")
reference = (mean - mean.mean()) / max(mean.std(ddof=1), 1e-8)
scores = candidate_log_scores - beta * reference[candidate_ids]
top10 = candidate_ids[np.lexsort((candidate_ids, -scores))[:10]]
```

This is **PopContrast-G**, the geometric reference. See [reference estimation and selection](experiments/benchmark/evaluate.py), [prefix forecasts](reproduction/search/analysis/prefix/code/prefix_select.py) and the [finite decoder](reproduction/search/analysis/prefix/code/finite.py).

## Results

### What can reranking recover?

We hold the width-20 beam candidates fixed for each of 5,000 test users per setting. The most frequent 20% of catalog items in training form the head. The remaining items form the tail. The target is the user's actual next item.

**Retrieved** counts tail targets in the candidate sets. **Tail R@10** divides top-ten tail hits by *all* tail targets, including those missed during search. Each arrow compares the original ranking with PopContrast-G. The last column gives the change in overall Recall@10 in percentage points (pp).

| Model / dataset | β | Retrieved | Tail hits | Tail R@10 | Δ overall |
|:--|--:|--:|--:|--:|--:|
| TIGER / Beauty | 0.5 | 68 | 25 → **35** | 0.90% → 1.26% | -0.02 pp |
| TIGER / Clothing | 0.75 | 55 | 16 → **19** | 0.52% → 0.62% | +0.20 pp |
| TIGER / Sports | 1 | 34 | 10 → **17** | 0.35% → 0.60% | +0.02 pp |
| TIGER / Toys | 1.5 | 146 | 76 → **101** | 2.42% → 3.22% | -0.20 pp |
| TIGER / ML-1M | 1 | 196 | 103 → **143** | 5.28% → 7.33% | +0.22 pp |
| TIGER / Games | 1 | 19 | 5 → **9** | 0.27% → 0.49% | -0.14 pp |
| Qwen2.5-1.5B / Beauty | 0.5 | 127 | 69 → **81** | 2.48% → 2.91% | -0.02 pp |
| Qwen2.5-3B / Beauty | 0.75 | 124 | 65 → **88** | 2.33% → 3.16% | -0.12 pp |
| SmolLM2 / Clothing | 0.75 | 79 | 28 → **38** | 0.91% → 1.23% | +0.18 pp |
| SmolLM2 / Games | 0.75 | 22 | 9 → 9 | 0.49% → 0.49% | -0.24 pp |

Tail recall improves in nine settings and ties in one. Overall recall rises in four settings and falls in six. The SmolLM2 runs use the 360M model. Games refers to Amazon Video Games 2023.

<details>
<summary><b>How much does the validation constraint matter?</b></summary>

The cells below count test tail hits. The blue panels constrain overall recall during validation. The pink panels also constrain recall for head targets. On MovieLens-1M, imposing both 95% floors reduces PopContrast-G's tail hits from 143 to 127. On Qwen2.5-3B / Beauty, the count falls from 88 to 69.

<p align="center">
  <a href="assets/readme/budgets.png"><img src="assets/readme/budgets.png" width="76%" alt="Test tail hit counts at four validation recall floors for MovieLens-1M and Qwen2.5-3B on Beauty."></a>
</p>

G averages log probabilities. A takes the log of the average probability. Empty uses a history with no items.

</details>

### What changes when search finds more items?

ISD uses item transitions and co-occurrences to guide beam search. We compare **rank fusion** with **PopContrast-G followed by the same fusion** on identical ISD candidates. These experiments use separate TIGER checkpoints, 7,000 test users per dataset and removal of previously seen input items without refill.

| Model / dataset | β | Retrieved | Tail hits | Tail R@10 | Δ overall |
|:--|--:|--:|--:|--:|--:|
| Beauty | 2 | 307 | 205 → **231** | 5.10% → 5.74% | -0.07 pp |
| Sports | 0.5 | 171 | 112 → **118** | 2.85% → 3.00% | +0.04 pp |
| Toys | 1.5 | 496 | 368 → **392** | 8.50% → 9.06% | +0.19 pp |

Of the **71** new tail hits, **51** were missing from the ordinary beam and ranked 11–15 under fusion alone. The combined ranking loses 15 previous tail hits and 45 head hits, for a net gain of 11 hits across the three test cohorts.

<p align="center">
  <a href="assets/readme/ranks.png"><img src="assets/readme/ranks.png" width="82%" alt="Initial ranks of 974 retrieved long-tail targets. Most gains occur just outside the top ten under fusion alone."></a>
</p>

Blue cells count targets. Pink circles mark gains also recovered by G alone. Diamonds mark gains unique to the combination among four rankings at the same weights. [Inspect the anonymous ranks](reproduction/data/ranks.csv) or [read the protocol](reproduction/README.md#evaluation-protocol).

## Full reproduction

The [TIGER](reproduction/search/analysis/prefix/reproduce.md) and [Qwen](reproduction/search/analysis/qwen/protocol.md) search protocols require the matching checkpoints and archived inputs. The training suites below cover fixed candidates and rank fusion. The [experiment guide](reproduction/README.md) covers environment setup, datasets, backbones, stages and expected outputs. Preview either experiment plan with only Python. A dry run writes no files and downloads no weights.

```bash
# Six TIGER settings, four adapted language model settings and three ISD studies
python -m reproduction.full --suite paper --dry-run

# All 33 benchmark settings plus the three ISD studies
python -m reproduction.full --suite all --dry-run
```

After [installing the training dependencies](reproduction/README.md#installation) on a CUDA machine, choose one run.

```bash
# One dataset, including preparation, training and evaluation
python -m reproduction.full --suite tiger --dataset beauty --device 0

# Fixed-candidate and ISD experiments
python -m reproduction.full --suite paper --download-models --device 0
```

The runner reuses prepared inputs and writes new experiments under `outputs/full/`. The original diagnostic TIGER training seeds were unrecorded. Fresh training can change the numbers. The quick replay provides the recorded comparison.

## Explore the project

| Resource | What you'll find |
|:--|:--|
| [Reproduction guide](reproduction/README.md) | Inputs, output paths, run selection and troubleshooting |
| [Benchmark recipes](configs/benchmark.json) | Per-run settings, training budgets and evaluation options |
| [Benchmark reference](experiments/benchmark/README.md) | Baselines, wider beams, filtering, latency and statistical tests |
| [Figure sources](assets/readme/README.md) | How to refresh the manuscript previews |
| [Benchmark plots](experiments/figures/README.md) | Additional plots from the separate local analysis archive |

The backbone implementations build on [genrec](https://github.com/phonism/genrec) and [TIGER](https://arxiv.org/abs/2305.05065). The statistical ISD experiments adapt [Understanding Semantic IDs](https://arxiv.org/abs/2607.24995) to a beam of 20.
