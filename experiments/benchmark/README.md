# Matched recommendation benchmark

All commands run from the repository root. Training and evaluation recipes are versioned in `configs/benchmark.json`. New models and prediction caches go under ignored `runs/`; retained result records live locally under ignored `results/benchmark/runs/`. The primary inventory is defined in `settings.py` and includes every reported checkpoint, including weak or unchanged outcomes.

## Data and model settings

Beauty, Sports, Toys, and Clothing preserve the original item mapping, RQ-VAE IDs, and chronological validation/test split. `export_data.py` checks exported targets and head/tail labels against the original score caches. `prepare_extended.py` builds MovieLens-1M and Amazon Reviews 2023 Games, Arts, and Books using the documented training-only encoding pipeline.

`run.py --list` lists the 33 primary settings. `run.py --run <setting> --stage train --print-command` reads `configs/benchmark.json` without requiring any result files. The three matched seeds use the same length-grouping protocol; separate padded controls remain identified. Three-, four-, five-, and six-token IDs preserve their recorded encoding definitions. The diagnostic checkpoint's training seed is unrecorded and is not invented by the runner.

Training budgets, checkpoint selection, adapter configurations, dataset hashes, and frozen evaluation strengths remain with each run. Qwen1.5B completes four epochs with a six-epoch scheduler horizon; `--stop-after-epochs` preserves that distinction. Evaluation explicitly uses FP32 for all four reported LLM settings, with repetition/no-repeat penalties disabled and complete-SID scores checked against direct teacher forcing.

## Paired evaluation

`evaluate.py` and `lcrec_evaluate.py` compare scores on identical validation/test users and width-20 candidate sets. The three validation rules are no overall-recall loss, a 5% relative loss budget, and a simultaneous-bootstrap-bound budget. Each includes raw ranking. Select tail recall first, then overall recall, then weaker correction. Fixed beta 0.75 is also reported. User intervals use paired resampling conditional on a checkpoint; training-seed SD is a separate statistic.

## Baselines and controls

The following examples assume completed training/evaluation caches under `runs/`:

```bash
# Tune priors, MMR, and auxiliary-model fusion on the same candidates.
python -m experiments.benchmark.rerank_baselines --split beauty \
  --checkpoint runs/beauty_s0_l3/best_model.pt \
  --assistant-checkpoint runs/sasrec_beauty_s1/best_model.pt \
  --prior-file runs/beauty_s0_l3/evaluation/priors.npz \
  --candidate-source runs/beauty_s0_l3/evaluation \
  --output runs/fair_baselines_beauty_seed0

# Extend the user cohort with frozen model, prior, and validation choices.
python -m experiments.benchmark.evaluate_full_users \
  --source runs/clothing_s0_l3/evaluation --output runs/full_users_clothing_s0

# Evaluate wider beams on the same sampled users.
python -m experiments.benchmark.evaluate_width_sweep \
  --source runs/beauty_s1_l4/evaluation --output runs/beauty_s1_l4_widths

# Finite-history-bank sensitivity; repeat for each retained checkpoint.
python -m experiments.benchmark.estimator_resampling --split beauty \
  --cache-dir runs/beauty_s1_l3_fast/evaluation \
  --background-dir runs/beauty_s1_l3_fast/evaluation \
  --output runs/beauty_history_sampling

# Measure request latency with an otherwise idle selected GPU.
python -m experiments.benchmark.benchmark --split beauty \
  --checkpoint checkpoints/legacy/beauty.pt --output runs/latency_beauty_b20
```

`evaluate_lookahead.py` retains the terminal-correction and search-potential controls. `audit_legacy_precision.py` and `analyze_legacy_precision.py` compare the original decoder with shared-score replay. `audit_llm_scores.py` and `audit_batched_search.py` check cached/direct and batched/single-history numerical agreement. These use validation examples for numerical diagnostics.

`audit_result_integrity.py` independently reconstructs recommendation metrics from saved per-user top-10 arrays. `audit_selected_estimators.py` compares frozen estimator selections and user segments. `audit_candidate_relevance.py` separates candidate availability from ranking within candidates. `audit_width_results.py` checks shared users, item identities, metrics, and inclusion/overlap relationships. `diagnose_prior_coupling.py` and `audit_classical_prior.py` quantify the retained model references.

Prediction arrays, checkpoints, and experimental outputs are ignored. The separately retained local analysis archive includes all nine finite-history-bank sensitivity studies, all three full Clothing cohorts, longer-ID controls, and the measured latency study. Restore that archive before running result-only analysis commands.

`python -m experiments.benchmark.compare_reference_variants` summarizes the
geometric and arithmetic estimator variants without retraining or selecting on
test results. It verifies score-bank hashes, computes the concentration of each
history's influence on the arithmetic log-reference, checks the Jensen-gap
identity, and summarizes the recorded 32-history resampling results. The compact
output is `results/benchmark/reference_variant_analysis.json`. Recomputing the
influence analysis requires the local `sampled_history_scores.npz` caches;
unavailable or mismatched banks are explicitly excluded. These influence weights
describe derivatives with respect to log-scores, not user relevance or statistical
effective sample sizes.

## Summaries and figures

These commands require the separately retained `results/` and `assets/plot_data/` inputs; they are not bundled with the code repository.

```bash
python -m experiments.benchmark.summarize
python scripts/check_results.py
python -m experiments.figures.build_tables
python -m experiments.figures.publication
```

The summaries contain all five operating rules for the 33 primary settings, 63 matched baseline rows, and 24 cohort rows. Only complete, distinct primary checkpoints enter the inventory. Encodings, precision controls, and finite-bank subsamples do not inflate the model count. Figures retain all recorded path points; no test-derived envelope or smoothing is applied.

`python -m experiments.benchmark.analyze_history_support` examines reference-gap
associations with paired arithmetic/geometric hits in four retained TIGER caches.
It fixes the existing validation choices, reconstructs selected rankings, and
controls for training frequency, raw rank groups, and the Top-10 score margin.
Outputs in `results/benchmark/history_support_analysis/` include the analysis
protocol, source hashes, target-item-clustered OLS intervals, raw-hit losses and
raw-miss recoveries, paired user intervals, and validation-to-test prediction
checks. It requires the local score-bank, candidate, top-10 and item-hit NPZ
files. Beauty is excluded because its matched candidate cache is unavailable.
These are exploratory target-conditioned associations, not causal explanations
or a new deployment policy. No recommender is trained and no test-driven strength is
selected. The finite-bank resampling study remains a separate analysis.

## Search complementarity with ISD

`isd_probe.py` independently implements the training-statistics provider and
prefix/final reciprocal-rank fusion from arXiv:2607.24995. It uses local legacy
TIGER checkpoints, verified 512-history geometric references, and no new training.
The paper's beam 50 is adapted to 20, with J=50 and kappa=60. Co-consumption uses
a fixed symmetric ten-position window (the source does not numerically specify
this window). All arms mask observed consumed items at completion, so these
results are separate from the existing primary tables.

```bash
python -m unittest experiments.benchmark.test_isd_probe
python -m experiments.benchmark.isd_probe --dataset beauty --device cuda
python -m experiments.benchmark.isd_probe --dataset toys --device cuda
python -m experiments.benchmark.isd_probe --dataset beauty --device cuda --n-test 7000 --test-offset 3000 --selection-source results/benchmark/isd_probe/beauty/selection.json --output results/benchmark/isd_confirmation
python -m experiments.benchmark.isd_probe --dataset toys --device cuda --n-test 7000 --test-offset 3000 --selection-source results/benchmark/isd_probe/toys/selection.json --output results/benchmark/isd_confirmation
python -m experiments.benchmark.summarize_isd_probe
```

The initial run fixes beta using 1,000 validation histories, then tests 3,000
histories. Confirmation uses a disjoint 7,000-history slice without retuning.
Each correction family has the same 5% relative validation accuracy budget
against its corresponding uncorrected pipeline. The summary retains every arm,
including ordering-only, search-only, complete ISD, and both composition choices.
Reports and prediction audits are written to `reports/isd_probe/`. CUDA runs
use two CPU threads, FP32, batch size four, and a 12% device-memory limit.

## Fixed-candidate replays

The CPU replays use the exported data and archived evaluation directories
under `results/benchmark/`. The history analysis accepts the original
per-method prediction archives in each run or compact copies under
`results/core_analysis/predictions/`. It also reads each run's
`candidate_relevance_audit.json`, validation selections and test metrics.
The diversity comparison additionally needs the original validation and
test candidate arrays for Sports, Toys, MovieLens-1M and padded Clothing,
plus the corresponding item embeddings. These inputs stay local.

```bash
python -m unittest experiments.benchmark.test_history_policy
OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark.history_policy
OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark.diversity_replay
```

The first replay reconstructs validation choices before testing. A history
share of at least two-thirds head items keeps the original list. Other
requests receive the original validation-selected strength. The random
control retains the same number of original lists, uniformly without
replacement. The randomization test uses absolute distance from the exact
conditional mean. McNemar tests compare paired binary hit outcomes.
Holm adjustment is separate for each method pair and metric over the ten
primary settings. The extra seeds and the 34,387 Clothing users outside
the main cohort are separate sensitivity analyses. The threshold and
reference-choice analyses are retrospective.

The second replay adapts the popularity threshold of Adomavicius and Kwon
(2012) and the greedy determinant criterion of Chen et al. (2018, Eq. 13).
Every reranker uses the same validation and test candidates within a run.
Selection maximizes the designated objective subject to retaining either
95% or 100% of raw validation hits. The primary objective is tail recall.
The coverage and intra-list dissimilarity objectives are sensitivity checks.

Both commands write aggregated JSON and CSV files under
`results/benchmark/history_policy/` and `results/benchmark/diversity_replay/`.
Recall, coverage and NDCG are fractions. Differences with a `_pp` suffix
are percentage points. Random policy means and quantiles use net hit counts.

### Audit and sensitivity to history filtering

After both replays above, run the audit on the same inputs. It also needs
the original training windows and the four runs' reference vectors and
sampled history scores. Keep Python assertions enabled.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark.audit_replay
```

The audit reconstructs popularity from training events and checks user IDs,
next-event labels, archived top-10 statistics and validation selections.
Validation and test may share people at different times. Only the later
test query can see the preceding validation event. In the history analysis,
`geometric_fixed_95` keeps the strength selected for uniform correction;
`geometric_gate_95` selects a strength on validation after retaining raw
lists for users whose fraction of head items is at least two-thirds.
For `geometric_gate_95`, the budget is computed over all validation
requests, including unchanged lists. `geometric_treated_95` computes the
budget only among requests below the two-thirds cutoff. Eligibility
depends on history alone, even when beta is zero or the order stays the
same. The `treated_scores` fields always use this same subset.
The suffixes 95 and 100 specify the minimum percentage of raw validation
hits retained. All history decisions use up to 50 non-padding items.
`by_raw_repetition` partitions the original results by whether any raw
top-10 item occurred in this input. It never imputes missing ranks.

Four complete beam archives support exact filtering and refilling within
the original candidates. The three policies retain everything, remove the
input window, or remove the entire observed prefix. Each reranker is
retuned against the corresponding filtered raw ranker on validation.
All users stay in the denominator, including those with short or empty
lists. Padding is excluded from coverage. The audit checks the unfiltered
top-10 item order for all 29 original score variants on both splits.
For each method pair and outcome, Holm correction covers the ten primary
runs for history comparisons or the four full archives within a filtering
policy. These retrospective checks condition on the fitted checkpoints
and selected strengths. They do not measure selection or training variance.

`results/benchmark/replay_audit/audit.json` stores the paired tests, splits
and counts. `comparisons.csv` contains one row per selected strategy.
The full beam analysis cannot be reconstructed from a top-10 archive alone.
