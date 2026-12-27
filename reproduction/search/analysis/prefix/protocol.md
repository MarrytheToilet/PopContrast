# Prefix and terminal selection at a fixed ranker

Exploratory extension on existing checkpoints. The following design was written before inspecting the new selection outcomes. Prior experiments, including Beauty lookahead pilots, were available during development.

1. Lock the existing full-catalog validation choices for G, A and Empty. No strength or schedule selected using the new test outcomes. Retain the original filter after decoding. Use width 20 paths at each step (41 decoder rows) with the original three checkpoints pooled and the two additional Beauty checkpoints separately.
2. Primary new comparison for G is the per-prefix mean over training histories of the best calibrated descendant score less the prefix score, plus the current prefix score. Each scored prefix is compared once, with no accumulation of previous bonuses. Compare with raw beams, applying the same correction just before terminal pruning and reranking afterwards. Additional controls include the maximal adjustment bound, prior-mass tilt, direct prefix normalization, a best mean descendant estimate and a forecast that ignores calibration. The prior-mass and upper-bound heuristics already exist in the project.
3. Measure full-catalog top-ten item agreement on all requests, preservation of full-catalog tail hits, the first pruning stage for each missed target, and realized tail, head, total hits and NDCG. Count both directions of changes. A different full-catalog ranking induces different reference lists. No claim of accuracy improvement from agreement alone. Same width and number of decoder rows do not establish the same wall-clock cost.
4. Pruned inference must use only expanded paths. Cached score replay must agree with stored ordinary-beam outcomes. Check a subset with a direct finite-width decoder. Outputs contain aggregates only.

## Post hoc comparison with reallocating the beam

After observing the change in first-loss depth, compare ordinary path selection at (10,30), (15,25), (20,20), (25,15), (30,10) retained prefixes. The final width stays at 20. Compare raw and G scoring on those paths and G before the last cut. Show all five allocations. This is a controlled budget comparison, not a replication of a published schedule. Use the three original checkpoints and retain the previous fixed validation weights. No allocation is selected for deployment from these results.
