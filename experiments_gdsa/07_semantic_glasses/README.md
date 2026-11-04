# Experiment 07: Glasses Semantic Verification

Experiment 05 unexpectedly produced a near-disentangled glasses traversal on
seed 367. This experiment verifies the three strongest visual candidates
(`04`, `06`, and `07`) without re-optimizing them.

The candidates are loaded from the local-response run of
`05_verify_hat_semantic/outputs/hat_candidate_directions.npz`. Editing uses the
same Hilbert chart, inverse-chart tangent normalization, and lambda range as the
source experiment. The original ranked SeFa glasses direction is rendered as a
baseline on every identity.

The verification set contains reference seed 367 and 15 new identities that
were not used by Experiments 05 or 06. Metrics report response similarity to
the SeFa glasses direction, leakage to the other four established semantics,
and leakage to the discovered eye close/open direction. Since SeFa glasses is
used as the reference, visual inspection is still required to judge whether a
candidate is cleaner than the baseline.

Run:

```bash
/home/rz/miniconda3/bin/conda run -n gdsa python \
  experiments_gdsa/07_semantic_glasses/run.py
```

