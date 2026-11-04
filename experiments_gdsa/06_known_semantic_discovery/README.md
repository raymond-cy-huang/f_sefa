# Experiment 06: Known Semantic Discovery

This experiment asks whether the current geometry/coherence method improves the
five established SeFa semantics:

- `smile` (rank 18)
- `glasses` (rank 10)
- `pose` (rank 7)
- `gender` (rank 1)
- `age` (rank 3)

Eye close/open is deliberately not a target or reported benchmark semantic.

For each target semantic, the experiment compares:

1. `baseline_sefa`: direct traversal along the original ranked SeFa vector;
2. `current_method`: a target-conditioned Hilbert-chart direction optimized
   for signed response coherence across training identities, while responses of
   the other four known semantics are residualized and low-frequency RGB
   changes are penalized.

Both methods are rendered for the same held-out identities and lambda values.
The CSV reports target-response retention, cross-identity structural response
coherence, non-target known-semantic leakage, and low-frequency nuisance ratio.
The target response is defined by the original SeFa direction, so the metrics
measure a coherence/nuisance tradeoff rather than independent semantic ground
truth; visual review remains required.

Run from the repository root:

```bash
conda run -n gdsa python \
  experiments_gdsa/06_known_semantic_discovery/run.py
```

Outputs are written to `outputs/`.

