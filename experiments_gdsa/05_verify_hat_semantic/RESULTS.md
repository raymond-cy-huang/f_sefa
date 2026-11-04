# Experiment 05 Results

## Runs

Two complete variants were retained:

1. `outputs/`: local response operator with `epsilon=0.1`;
2. `outputs_large_step/`: non-local response operator with `epsilon=4`.

Each run contains:

- a full 512-dimensional search;
- 8 ranked candidates;
- anchors 131, 331, and 211;
- 10 disjoint held-out identities;
- lambda values from -8 through +8;
- 936 individual images and 13 comparison grids.

## Visual result

The local run did not produce a hat appearance/disappearance direction. Seed
131 retained its existing hat with only weak material or colour changes. Seed
331 and all held-out identities remained without a hat. The candidates mostly
represented weak hair, colour, glasses, clothing, or background changes.

The large-step run captured a stronger nonlinear effect. Candidate 06 produced
a dark headwear/band-like structure at positive lambda for anchor seed 331 and
modified the material/colour of the existing hat for anchor seed 131. However,
none of the ten held-out identities showed consistent hat appearance or
disappearance under candidate 06. The effect therefore did not generalize.

## Candidate 06 evidence

For the large-step run, candidate 06 had:

- coherence score: `0.2211`;
- mean held-out target/protected norm ratio: `0.7698` (highest of the eight);
- mean held-out known-semantic leakage: `0.1285`;
- mean held-out eye-response leakage: `0.1457`.

These measurements confirm that the direction is localized to the upper-head
region and relatively distinct from the measured known semantics. They do not
establish that the localized change is specifically a hat.

## Conclusion

The hat semantic hypothesis is **not verified** by this experiment. The
large-step response demonstrates that seed 331 contains a nonlinear headwear
transition, but the transition is anchor-specific rather than a shared global
direction. ROI localization alone cannot distinguish headwear from hair, head
shape, or local colour/texture.

A stronger follow-up would require an explicit hat signal, such as a face
parser with a hat class or manually labelled positive/negative endpoint pairs.
That signal could be used to optimize monotonic hat probability while retaining
the current face, background, known-semantic, eye, and illumination penalties.

