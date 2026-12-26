<h1 align="center">PopContrast</h1>

<p align="center">
  <strong>Retrieved but Overlooked: Recovering Long-Tail Items in Generative Recommendation</strong>
</p>

<p align="center">
  <a href="#quick-reproduction"><b>Quick reproduction</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#full-reproduction"><b>Full reproduction</b></a> &nbsp;·&nbsp;
  <a href="reproduction/README.md">Experiment guide</a> &nbsp;·&nbsp;
  <a href="https://anonymous.4open.science/r/PopContrast/">Anonymous code</a>
</p>

<p align="center">
  <a href="#quick-reproduction"><img alt="Replay with Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-387BB6?style=flat-square"></a>
  <a href="reproduction/data"><img alt="CPU replay with zero dependencies" src="https://img.shields.io/badge/CPU_replay-standard_library-407E81?style=flat-square"></a>
  <a href="#results"><img alt="10 fixed-candidate settings" src="https://img.shields.io/badge/Fixed_candidates-10_settings-C94B7B?style=flat-square"></a>
  <a href="#what-changes-when-search-finds-more-items"><img alt="974 retrieved tail targets" src="https://img.shields.io/badge/ISD-974_targets-785D9C?style=flat-square"></a>
</p>

A generative recommender can retrieve a user's next purchase, rank it **12th** and show only the **top ten**. Popularity Contrast (PopContrast) compares each candidate's current score with the score the same model typically gives it across user histories. It reorders the existing candidates with one stored value per item and no retraining.

<p align="center">
  <a href="assets/readme/overview.png"><img src="assets/readme/overview.png" width="100%" alt="Offline, the generator scores each catalog item across shared histories. Online, subtracting the scaled reference moves B ahead of C for the second slot."></a>
</p>

On **Qwen2.5-3B / Beauty**, the generator retrieves 124 long-tail targets. Of these, 65 reach the top ten. PopContrast recovers 26 of the remaining 59 and loses 3 previous hits, bringing the total to **88**. Head hits fall by 29, so overall recall changes by **−0.12 percentage points**.

## Quick reproduction

From the repository root, run this command with Python 3.10 or newer. It works offline with the standard library.

```bash
python -m reproduction.quick --check
```

The replay selects the correction strength on validation data, computes both [results tables](#results) and checks them against this README. It also recounts which of the 974 retrieved tail targets crossed the cutoff under item-supported decoding (ISD).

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

1. **Estimate offline.** Score every item on the same sample of training histories. Average the log scores for each item, then standardize the averages across the catalog to obtain its reference.
2. **Rerank online.** Subtract the scaled reference from each candidate's current score. In the overview, B passes C because C usually scores higher. An item missing from the candidate set cannot enter the list through this step.
3. **Choose the strength.** On validation users, maximize long-tail Recall@10 while retaining at least 95% of the original overall Recall@10. This constraint applies to the validation cohort. Individual groups can lose more hits.

```python
import numpy as np

# log_scores has shape [sampled histories, catalog items].
mean = log_scores.mean(axis=0, dtype="float64")
reference = (mean - mean.mean()) / max(mean.std(ddof=1), 1e-8)
scores = candidate_log_scores - beta * reference[candidate_ids]
top10 = candidate_ids[np.lexsort((candidate_ids, -scores))[:10]]
```

This is **PopContrast-G**, the geometric reference. See [reference estimation and selection](experiments/benchmark/evaluate.py) and [candidate search](experiments/benchmark/search.py) for the implementation.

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

The [experiment guide](reproduction/README.md) covers environment setup, datasets, backbones, stages and expected outputs. Preview either experiment plan with only Python. A dry run writes no files and downloads no weights.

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

# All experiments behind the two README tables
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
