# Experiment 09 Results

## Verdict

No new nose semantic is validated by this experiment.

The experiment successfully completed a full 512-dimensional training-free
search with separate training, selection, and held-out identities. Both the
ReSeFa-style energy quotient and the GDSA cross-identity coherence quotient
found directions whose finite-difference response is concentrated more in the
nominal nose ROI than in the normalized surrounding-face channel. However, the
visible traversals are dominated by eye state/gaze, expression, nearby facial
shape, and local tone. None of the candidates shows a sufficiently clear,
monotonic, cross-identity change in nose width, length, bridge, tip, or nostril
geometry to justify semantic naming.

## Split discipline

- Training: seeds 11, 29, 47, 71, 89, 107.
- Selection: seeds 131, 149, 167, 191.
- Held-out evaluation: seeds 211, 233, 257, 281, 307, 331, 349, 389.

Held-out results were not used to fit the operators, order candidates, set
direction signs, or tune hyperparameters.

## Selection evidence

The representative candidates were chosen using selection data only:

| Branch / candidate | Mean nose/outside response | Mean max known-or-eye leakage | Mean response-pattern cosine |
|---|---:|---:|---:|
| ReSeFa energy / 00 | 2.308 | 0.186 | 0.469 |
| ReSeFa energy / 03 | 2.004 | 0.230 | 0.608 |
| GDSA coherence / 00 | 1.724 | 0.292 | 0.804 |

The GDSA numerator improves response-pattern consistency across selection
identities, but this alone does not make the response semantically correct.
Visual inspection shows that the coherent response still includes prominent
eye, expression, and appearance changes.

## Held-out evidence

| Branch / candidate | Mean nose/outside response | Mean max known-or-eye leakage | Mean response-pattern cosine |
|---|---:|---:|---:|
| ReSeFa energy / 00 | 1.764 | 0.251 | 0.412 |
| ReSeFa energy / 03 | 1.533 | 0.230 | 0.443 |
| GDSA coherence / 00 | 1.361 | 0.284 | 0.679 |

The held-out set preserves the same trade-off: the ReSeFa-style branch has
stronger nominal ROI locality, while the GDSA branch has a more consistent
response pattern. The grids do not support a nose-specific semantic in either
case. In particular, a soft fixed ellipse centered on the nose is still
sensitive to expression-induced motion in the surrounding cheeks and eye
region, and pixel-space pattern coherence can consistently reward that coupled
motion.

## What is established

1. The paper-motivated nose ROI is a feasible training-free search target in
   the existing Legendre+sinh response framework.
2. Cross-identity response coherence measurably improves spatial-pattern
   consistency relative to a pure regional-energy quotient.
3. A high region-to-surrounding response ratio is not sufficient evidence for
   a human-interpretable local semantic.

## What is not established

- nose size, length, width, bridge, tip, or nostril control;
- independence from gaze, eye aperture, eyebrow motion, mouth state, pose,
  illumination, identity, or background;
- a semantic validity radius or polarity-consistent monotonic interval;
- superiority over ReSeFa for semantic correctness.

## Required next experiment

The next attempt must use experiment number 10 and must not overwrite this
run. It should replace the single broad soft ellipse with a narrower or
landmark-aligned nose mask and explicit eye, eyebrow, mouth, and cheek nuisance
regions. Candidate selection should include nose landmark geometry and reject
directions whose eye/mouth displacement exceeds a pre-registered threshold.

## Preservation and immutability

The complete smoke run and full run are retained. The full run contains 960
individual traversal images, 24 grids, directions, manifests, per-seed metrics,
and consistency metrics. The output guard was tested and correctly refused a
second write to the non-empty `outputs/` directory.

