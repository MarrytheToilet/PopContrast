# Reproducing the prefix study

This extension uses the five archived TIGER checkpoints listed in analysis/locked/provenance.json. The original Beauty, Sports and Toys test cohorts have 7,000 requests each. The extra Beauty checkpoints (training seeds 11 and 12) use the same Beauty requests. Keep them separate. The analysis evaluates decoding and does not retrain the generators.

## Aggregate checks

From the directory containing this file, run the following with Python 3.10 or newer. Only the standard library is needed.

~~~sh
python3 -B code/checks.py
python3 -B code/retention.py
python3 -B code/report.py
python3 -B code/display.py
~~~

The first command verifies the five lists of methods, the accounting of pruning losses and hits, the number and equality of direct-decoder fingerprints, the 45 allocation rows and the four-item example. The second reconstructs head and tail retention from anonymous histograms. The third prints the original three-cohort aggregate. The fourth writes the upper panel of Table 4 to stdout. In the manuscript directory, make verify additionally checks the LaTeX fragment and the benchmark tables. These checks use archived summaries. They cannot reconstruct predictions from hashes.

| File | Contents |
| --- | --- |
| protocol.md | Exploratory design followed by a separate, post hoc reallocation analysis |
| results.csv | 19 policies for each of five checkpoints, including the original generator |
| total.csv | Raw counts over the three original checkpoints. Agreement and NDCG are percentages |
| retention.csv | Request counts by the number of exhaustive tail entries and the number of matched tail and head entries. The three original cohorts are pooled by summing counts. |
| allocations.csv | Five reallocations of the same 40 non-root decoder rows, three scoring choices and three datasets. No schedule was tuned |
| parity.csv | Width-50 comparisons, G paired tail changes, and hashes of the local replay |
| finite.jsonl | A800 results, one row per checkpoint. Fields are name, hash, number of timed requests per policy, prefix disagreements, and median milliseconds for ordinary, last-cut and forecast decoding |
| reference_check.csv | Maximum absolute difference between the offline reconstruction and the frozen reference vector in log units |
| sensitivity.csv | Post hoc rerun with the reconstructed G vector throughout and the same validation weights |

## How to read Table 4

For each request let **t** be the number of long-tail items in its exhaustive top ten, **a** the number of these retained by the beam, and **b** the number of retained head items. The row (full_tail, kept_tail, kept_head, requests) stores (t, a, b, count) for requests sharing the same counts. Weight each row by its count. Tail retention is the sum of a divided by the sum of t. Head retention is the sum of b divided by the sum of (10 − t). Overall overlap uses (a + b) over ten. Exact counts requests where a + b equals ten. These ratios pool entries across all requests, including those with zero tail or zero head entries. No padding counts as a match.

This post hoc breakdown measures the popularity of displayed items independently of the held-out target group. In the histogram, full_tail counts entries per request. In results.csv, full_tail counts held-out long-tail targets hit by exhaustive scoring. The latter is 228 for G across the original cohorts, whereas the denominator for tail retention is 54,782. The two extra Beauty runs reuse users and stay separate.

## Estimands and controls

Full-catalog ranking and each beam use the same catalog score, coefficient, input filter and history. For each request, overlap is the intersection size of the two top-ten item sets divided by ten. Exact counts requests with the same set, ignoring order. Every missing item contributes to its first loss at depths one, two or three. Missing1 through missing3 instead cover only held-out tail targets that the exhaustive ranking hits. The beam expands completed identifiers to every colliding item and removes seen items after the last cut, without refill. A full-catalog hit can be lost to pruning. A beam-only hit occurs if pruning removes enough higher-scoring competitors. Gains and losses in results.csv compare each policy with ordinary reranking for its own reference on the same requests. DCG is a sum over requests with one relevant item apiece.

* Rerank keeps raw paths at every step. Terminal only changes the last cut. Both use the same final item score.
* Forecast adds the average across 512 training histories of the best calibrated descendant score minus the raw prefix score. It uses the exact calibrated score at the last cut. Only the unadjusted prefix score propagates. All other non-rerank controls use that same last cut.
* Best_mean takes the maximum after averaging complete scores. Best_raw drops calibration only inside the forecast. Direct subtracts the mean raw prefix score times the item coefficient beta divided by the catalog standard deviation of G.
* Bound adds the greatest available descendant adjustment. Mass adds the log ratio of the subtree's tilted and original geometric reference masses. Code in prefix_select.py spells out the reductions.
* For computing the forecast, all references including Empty require 512 training histories. Reranking or changing just the last cut with Empty needs only a single catalog pass. No additional online ranker is required. Recompute the prefix offsets offline if the reference or coefficient changes.

The original study froze the archived item scores. Recomputing G on the supplied training windows differs by up to 0.0691 log units for the first three checkpoints. The cause of this discrepancy is unresolved. All controls use the archived vector for item adjustment. The forecast uses jointly reconstructed training scores for its history-level maximum. As a post hoc sensitivity check, we replace G everywhere by the new mean without changing the selected weights. For each of the three original checkpoints, all three policy tail counts are unchanged. The pooled head counts are unchanged as well. The forecast's top-ten overlap changes from 202,093 to 202,079 entries out of 210,000.

Repeated SIDs with floating-point drift below 0.0001 use a common raw score from the first item. The stored G vectors already tie exactly for such items. A and Empty keep their archived tiny differences. Ties between codes use lexicographic SID order and ties between items use item ID. Full comparisons against the original width-20 archive are checked during replay.

## Replay with private inputs

This requires a complete PopContrast research checkout and the authorized private inputs. Lightweight archives omit model weights, user histories, target labels, original row indices and full-catalog matrices. The original three training seeds are unknown. Hashes identify the exact checkpoint files. Run from the root of the corresponding research checkout, with the analysis files under reproduction/search or paper/sigir2027. Use a separate scratch copy to avoid replacing previous summaries.

The benchmark tree must contain data/{beauty,sports,toys}.npz, the matching private_inputs directories under sigir_followup/audit_locked_20261227, full test matrices, and the saved width-20 and width-50 candidate files used by validate_paths.py. stage.py verifies the files and ordered row hashes. It exports only the required model, item references, tokens, histories, model code and metadata to the GPU work directory. Do not distribute this directory.

~~~sh
set -eu
ROOT=reproduction/search
if [ ! -d "$ROOT/analysis" ]; then ROOT=paper/sigir2027; fi
P=$ROOT/analysis/prefix
C=results/benchmark/sigir_followup/prefix_20261227
B=$(mktemp -d)
S=$B/gpu
python3 -B "$P/code/stage.py" "$S"
(
  cd "$S"
  python3 -B prefix_cache.py
  python3 -B prefix_select.py
  python3 -B finite.py
  python3 -B finite_summary.py > finite.jsonl
)
mkdir -p "$C"
cp "$S"/selected/*.npz "$C/"
cp "$S/finite.jsonl" "$P/"
python3 -B "$P/code/replay.py"
python3 -B "$P/code/validate_paths.py"
python3 -B "$P/code/reference_check.py" "$S"
python3 -B "$P/code/allocate.py" "$S"
python3 -B "$P/code/sensitivity.py" "$S"
python3 -B "$P/code/report.py" --collect
python3 -B "$P/code/retention.py" --collect
python3 -B "$P/code/checks.py"
python3 -B "$P/code/display.py" "$ROOT/tables/prefix.tex"
~~~

The archived runs used an RTX 3090 with PyTorch 2.8.0 and NumPy 1.26.4 for replay inputs and an A800-SXM4-80GB with PyTorch 2.12.1 for direct decoding. The commands above also work on a single compatible CUDA device. To repeat the cross-device check, run the GPU block on both devices, using the RTX selected files and A800 finite.jsonl. The two input manifests must match. Prefix caching is an evaluation shortcut. The finite decoder expands only surviving paths without opening test full-catalog scores.

For the original checkpoints each policy ran ten warm-ups and 128 timed requests. Each additional Beauty checkpoint ran ten warm-ups and 32 timed requests. Direct hashes cover all 498 requests including warm-ups for three G policies, or 1,494 ordered recommendation lists. For each checkpoint the SHA-256 input is a sorted-key JSON dictionary from policy and local row number to the returned list. Timing includes per-request encoding, beam selection, filtering and ranking with batch size one. It excludes offline construction of the forecast tables. These are separate hardware measurements from the width-20 versus width-50 comparison.
