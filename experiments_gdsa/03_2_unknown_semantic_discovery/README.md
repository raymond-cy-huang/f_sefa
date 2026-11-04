# Experiment 03.2: Full-Space Unknown Semantic Discovery

This experiment continues Experiment 03 by searching only the ranked SeFa
directions that were not included in its first-128-rank search.

The five known exclusion directions (`gender`, `age`, `pose`, `glasses`, and
`smile`) remain excluded. Consequently:

- the original search used 128 ranks minus 5 known ranks = 123 directions;
- ranks 128 through 511 add 384 previously unsearched directions;
- the new search is exactly ranks 128 through 511 = 384 directions;
- the five known ranks are already outside this range, while their image-space
  responses are still residualized during optimization.

All other discovery choices follow the structural-penalty run:

- face-centered grayscale edge/high-pass response features;
- low-frequency RGB nuisance penalty with weight 3.0;
- response resolution 64;
- eight jointly optimized candidate directions;
- the same train and held-out seeds for direct comparability;
- held-out traversals at lambda `-6, -4, -2, 0, 2, 4, 6`.

The implementation reuses the Experiment 03 algorithm without modifying its
source. Only the argument defaults and experiment provenance are specialized
here.

Run from the repository root:

```bash
conda run -n gdsa python \
  experiments_gdsa/03_2_unknown_semantic_discovery/run.py
```

Outputs are written to `outputs_remaining_ranks_128_511/`. The earlier
full-512 run under `outputs/` is retained separately and is not overwritten.

For exhaustive review, the full 384-direction eigensystem is written to
`outputs_all_384_candidates/`. Candidates are ordered by coherence score and
split into 48 batches of eight for visualization. With three held-out seeds and
seven lambda values, this produces 8,064 individual images and 144 grids.

