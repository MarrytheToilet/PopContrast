# Reproducing PopContrast

[Project](../README.md) · [Installation](#installation) · [Training and evaluation](#training-and-evaluation) · [Protocol](#evaluation-protocol) · [Outputs](#outputs)

All commands start in the repository root. Use Python 3.10+ with assertions enabled. The quick and full paths share [the validation and reporting code](quick.py).

| Goal | Entry point | Required inputs |
|:--|:--|:--|
| Rebuild the [search tables](search/README.md) and check retention by popularity | `python -m reproduction.search` | Included counts and Python |
| Reproduce the fixed-candidate and fusion tables | `python -m reproduction.quick --check` | Included CSVs and Python |
| See the training plan | `python -m reproduction.full --suite all --dry-run` | Python and [the recipes](../configs/benchmark.json) |
| Train and evaluate the main experiments | `python -m reproduction.full --suite paper --download-models` | CUDA, genrec, access to datasets and model weights |
| Include additional seeds, encodings and backbones | `python -m reproduction.full --suite all --download-models` | Same setup plus the Arts and Books datasets |

## Search replay

Run python -m reproduction.search to check both panels of Table 4 and the Qwen transfer in Table 5. The [search guide](search/README.md) links the grouped observations and the TeX fragments. Read the [TIGER](search/analysis/prefix/reproduce.md) and [Qwen](search/analysis/qwen/protocol.md) protocols before running GPU scoring. This step uses archived inputs separate from the training suites.

## Quick replay

```bash
python -m reproduction.quick --check
```

The standard-library replay selects β from the validation counts and only then reads the corresponding test result for reporting. It checks the arithmetic of gains and losses, reconstructs the ISD hit transitions from individual ranks and compares the two resulting Markdown tables with the README. Use `--output PATH` to change the destination. The replay takes no model checkpoints or user logs.

| Input | Unit of observation |
|:--|:--|
| [fixed.csv](data/fixed.csv) | One row per setting, split and strength. Ten settings × two splits × eight strengths. |
| [search.csv](data/search.csv) | Three ISD datasets. Each has an eight-point validation grid and the original and selected test rows. |
| [ranks.csv](data/ranks.csv) | One anonymous row for each of 974 retrieved tail targets on the ISD confirmation sets. |

In the first two files, `users` is the number of requests, `hits` counts exact next-item matches in the top ten and `tail_users` counts all tail targets. `retrieved` counts tail targets available for ranking. `gained` and `lost` compare each method with its own uncorrected ranking on the same users. All counts are integers.

Ranks start at 1. `raw_rank` and `g_rank` are the generator ranks before and after correction. `before` and `after` are the corresponding ranks with item support fused in. All four use the same ISD candidates and the combination's selected weight. `shared` means the ordinary beam also found the target. `isd_only` means only ISD found it. The rank file omits unretrieved targets, so use the search file for recall denominators.

## Installation

Use a separate environment for GPU training. The commands below target Linux, Python 3.10 and a CUDA GPU with BF16 support. Install the PyTorch build suitable for your driver. The standalone ZIP includes the pinned genrec source and its MIT license. A Git checkout fetches the same revision below. Its dataset loader and model files must be available under `genrec/`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if [ ! -d genrec ]; then
  git clone https://github.com/phonism/genrec.git genrec
  git -C genrec checkout --detach fb4bd1a1832df0312580a705d3440d1988856e31
fi
python -m pip install --no-deps -e ./genrec
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
make test
```

Both hardware checks should print `True`. W&B logging is disabled. The upstream trainers import its package at startup.

### Models and datasets

The default Amazon encoder is `sentence-transformers/sentence-t5-xl`. Set `PC_ENCODER` to an absolute local path for offline use. For the language model suites, `--download-models` invokes the Hugging Face CLI for the selected backbones. To provision them separately, run the following and omit the download flag on subsequent runs.

```bash
hf download sentence-transformers/sentence-t5-xl --local-dir models/sentence-t5-xl
export PC_ENCODER="$PWD/models/sentence-t5-xl"
hf download Qwen/Qwen2.5-1.5B --local-dir models/Qwen2.5-1.5B
hf download Qwen/Qwen2.5-3B-Instruct --local-dir models/Qwen2.5-3B-Instruct
hf download HuggingFaceTB/SmolLM2-360M --local-dir models/SmolLM2-360M
```

Use `--model-root PATH` for a directory containing the three LM subfolders. The tokenizer and model loaders read local files. The encoder is configured separately.

| Dataset keys | Preparation on a fresh checkout |
|:--|:--|
| `beauty`, `clothing`, `sports`, `toys` | genrec prepares the Amazon 2014 reviews and metadata. The runner fits the RQ-VAE tokenizer and diagnostic TIGER, caches catalog scores and [exports aligned splits](../experiments/benchmark/export_data.py). |
| `ml1m` | [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) with title and genre features. |
| `games2023`, `arts2023`, `books2023` | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) 5-core ratings with training-only item factors. Arts and Books are used in the expanded suite. |

For manual staging, put the original Amazon category files under `genrec/dataset/amazon/raw/<split>/` with the names in `genrec/genrec/data/amazon.py`. For example, Beauty needs `reviews_Beauty_5.json.gz` and `meta_Beauty.json.gz`. Put the extended dataset files under `results/benchmark/raw/` using the [source filenames](../experiments/benchmark/prepare_extended.py). Data and model downloads are subject to their providers' terms and availability.

## Training and evaluation

Start with one split. A dry run prints the commands for the files currently present. Data preparation skips existing bundles.

```bash
python -m reproduction.full --suite tiger --dataset beauty --dry-run
python -m reproduction.full --suite tiger --dataset beauty --device 0
```

Choose a suite with `--suite`. The default is `paper`. Jobs run sequentially on the selected device.

| Suite | Runs |
|:--|:--|
| `tiger` | Six primary seed-1 TIGER settings. Beauty and Clothing use the length-grouped recipes. |
| `lm` | Two Qwen2.5 models on Beauty and SmolLM2-360M on Clothing and Games. |
| `isd` | Beauty, Sports and Toys with the diagnostic TIGER checkpoints. |
| `paper` | All three suites above, covering the fixed-candidate and ISD tables. |
| `all` | All 33 [recorded benchmark settings](../experiments/benchmark/settings.py), including the ten primary settings, plus all three ISD studies. |

To reproduce the full benchmark in stages, use the same output root throughout. The one-command equivalent is `python -m reproduction.full --suite all --device 0 --download-models`.

```bash
python -m reproduction.full --suite all --stage prepare --device 0 --download-models
python -m reproduction.full --suite all --stage train --device 0
python -m reproduction.full --suite all --stage evaluate --device 0
# Rebuild CSV reports from completed predictions without network access or GPU inference.
python -m reproduction.full --suite all --stage summarize
```

- **Preparation** trains the original Amazon tokenizer and diagnostic TIGER where missing. It can take substantial time, even for one category. The new seed-controlled TIGER jobs reuse the tokenizer.
- **Training** follows [the recipe runner](../experiments/benchmark/run.py). The Qwen2.5-1.5B run stops after four epochs on a six-epoch schedule. SASRec and HSTU perform evaluation inside training. The diagnostic Beauty checkpoint is evaluated directly.
- **Evaluation** uses the trained models. It runs both ISD cohorts for each selected search dataset and regenerates summaries. For an ISD-only run with prepared inputs, use `python -m reproduction.full --suite isd --stage evaluate --device 0`.
- **Summarization** reads the saved predictions, verifies validation choices and reconstructs the four ranks from cached candidates, scores and training statistics. This step needs the model environment's Python packages and split bundles.

For a specific non-primary seed or a custom training job, inspect the individual commands first.

```bash
python -m experiments.benchmark.run --list
python -m experiments.benchmark.run --run beauty_s0_l3/evaluation --stage train --print-command
```

## Evaluation protocol

The last interaction is the test target, the preceding interaction is the validation target and earlier interactions are training data. The model sees up to 50 previous items. The most frequent fifth of the catalog by training count is the head. The target determines the evaluation group.

The geometric reference averages complete identifier log scores over shared training histories, then standardizes across the catalog. The grid is `0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2`. Each pipeline retains at least 95% of its own original overall validation hits. Among eligible settings choose the most tail hits, then the most total hits, then the smallest β. Zero preserves the original order.

| Setting | Fixed candidates | ISD |
|:--|:--|:--|
| Validation / test requests per setting | 5,000 / 5,000 | 1,000 / 7,000 |
| Reference histories | 128 for TIGER, 32 for LMs | 512 |
| Already seen items | Allowed | Remove input items after search without refill |
| Baseline | Generator order | Rank fusion on ISD candidates |
| Correction | Rerank completed items | Correct generator scores before final fusion |

ISD uses width 20, 50 items for statistical support and reciprocal-rank fusion with constant 60. The initial run fixes the strength on validation and evaluates a 3,000-user pilot. Confirmation reuses that choice on the next 7,000 test users. The two test cohorts are disjoint. Across the three confirmation cohorts, 21 tail targets enter the top ten only with the combination among the four rankings compared. This count depends on those rankings and weights.

The original diagnostic training seeds were unrecorded. Matching the exact ISD predictions needs the original checkpoints and matching split files. The runner checks their hashes before search. Fresh model fits, regenerated IDs, software versions and hardware can change results. Use the quick path to reproduce the recorded numbers.

## Outputs

`--output-root` defaults to `outputs/full/`. Choose a fresh path for independent fits. Training and standard evaluation can skip completed jobs. The ISD stage reruns its two cohorts when requested. The shared input files under `results/` and `genrec/` are independent of this option.

| Path under the output root | Contents |
|:--|:--|
| `runs/<recipe>/` | Training history, checkpoint or adapter, evaluation metrics, selected strengths, candidate scores and top-ten predictions |
| `isd_probe/<dataset>/` | Validation selection and pilot results |
| `isd_confirmation/<dataset>/` | Frozen selection, fresh test rankings and candidate pools |
| `summary/<suite>/<dataset-or-combined>/inputs/` | Rebuilt count grids and anonymous ranks for the selected experiments |
| `summary/<suite>/<dataset-or-combined>/` | Applicable subsets of `fixed.csv`, `search.csv`, `rank_bands.csv` and the per-run `benchmark.csv` |

Prepared split bundles live in `results/benchmark/data/`. Keep each NPZ with its matching JSON metadata. The original Amazon checkpoints live at `genrec/out/tiger/amazon/<split>/best_model.pt`. To start entirely from scratch while preserving an existing analysis archive, use a separate checkout.

### Additional analyses

The 33 settings cover the benchmark inventory. The [supplementary experiments](../experiments/benchmark/README.md) include candidate expansion, reranking baselines, filtering, historical preferences, latency and sensitivity analyses with additional inputs. The [benchmark figure builders](../experiments/figures/README.md) use the separate local analysis archive. These commands have different input requirements from the self-contained quick replay.

The standalone reproduction bundle also includes the paper's numerical analysis scripts and aggregate records under `paper/sigir2027/`. In that bundle, regenerate the eight data-driven table fragments and three data-driven figures with the following commands. The dataset summary and first two figures are fixed inputs.

```bash
python -m pip install -r requirements-analysis.txt
make -C paper/sigir2027 verify tables plots
python scripts/render_readme.py --figures paper/sigir2027/figures
```

Use a separate CPU environment for this last step if the analysis and training package versions differ.
