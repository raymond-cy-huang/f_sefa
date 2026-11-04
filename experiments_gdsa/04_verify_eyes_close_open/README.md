# Experiment 04: Verify Eyes Close/Open

This experiment performs a held-out visual verification of candidate 00 from
`03_unknown_semantic_discovery/outputs_structural_penalty`.

It does not retrain or rediscover a direction. The saved Hilbert-space
`candidate_q[:, 0]` is loaded directly so that its identity and sign are
preserved. Ten new generated identities are traversed from lambda -10 to +10
in steps of two. Only candidate 00 is rendered.

The samples are generated StyleGAN portraits from deterministic latent seeds;
they are not external photographs.

Run from the repository root:

```bash
conda run -n gdsa python \
  experiments_gdsa/04_verify_eyes_close_open/run.py
```

Outputs are written to `outputs/`:

- one 11-column traversal grid per held-out seed;
- individual PNG files under `outputs/images/`;
- `image_manifest.csv` with seed/lambda/file provenance;
- `experiment_config.json` with the source direction fingerprint and all
  rendering parameters.

The visual verification question is whether the direction produces a
consistent eye-open to eye-closed transition across identities. Other facial
changes are recorded as coupling, not treated as an automatic failure.

