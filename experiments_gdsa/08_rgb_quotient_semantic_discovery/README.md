# Experiment 08: RGB-Quotient Semantic Discovery

This experiment treats global and low-frequency RGB response as a nuisance
subspace of the generator-response Hilbert space. It keeps the existing
Legendre Hilbert basis, sinh chart, response operator, and generator Jacobian.

The same full 512-dimensional Jacobian measurements are reused for three
generalized operators with RGB penalty strengths 1, 3, and 6. Each operator
returns eight anonymous candidates. Known SeFa responses and the discovered eye
close/open response are softly penalized rather than deleting their latent
ranks.

Response channels:

- face-centered grayscale edges/high-pass: semantic coherence reward;
- RGB DC: global colour and brightness nuisance;
- low-frequency luminance with DC removed;
- low-frequency opponent chroma with DC removed;
- background edges/high-pass;
- projection onto known and eye response functions.

Search uses a local finite-difference epsilon of 0.1. Visual traversal follows
the exact Hilbert chart path at lambda `-12, -8, -4, 0, 4, 8, 12`.

Run:

```bash
/home/rz/miniconda3/bin/conda run -n gdsa python \
  experiments_gdsa/08_rgb_quotient_semantic_discovery/run.py
```

