# Experiment 05: Verify Hat Semantic

This experiment tests the hypothesis suggested by seeds 131 and 331: a
headwear-related factor may be distributed across several entangled SeFa
directions.

The search keeps all 512 ranked SeFa directions, including the five established
semantics. This is intentional: removing those ranks could also remove the hat
component observed in their traversals. The operator rewards coherent edge and
high-pass response in an aligned upper-head region while penalizing response in
the central face, non-head background, and low-frequency RGB channels.

No face-parsing checkpoint with a hat class is available locally, so this is a
label-free ROI verification experiment rather than supervised hat detection.
Candidates may represent hair, head shape, or headwear until held-out visual
review confirms otherwise.

Defaults:

- discovery anchors: 131, 331, 211;
- 10 disjoint held-out identities;
- 8 ranked candidates;
- lambda range: -8 through +8;
- full 512-dimensional search span.

Run from the repository root:

```bash
/home/rz/miniconda3/bin/conda run -n gdsa python \
  experiments_gdsa/05_verify_hat_semantic/run.py
```

