# Experiment 09: Nose-Region Semantic Discovery

## Motivation

ReSeFa (Zhu et al., ICML 2022) reports that a rough nose region can expose
local shape factors such as nose size without annotations or training. Its
appendix also shows an important limitation: the leading regional eigenvectors
are not automatically clean semantic axes. Several directions change nearby
expression, illumination, or identity-related appearance at the same time.

The existing project experiments already cover five ranked SeFa semantics,
the eye-close/open candidate, hat-related candidates, glasses verification,
and global RGB-nuisance suppression. They do not contain a dedicated
nose-region discovery experiment. Experiment 09 therefore tests whether the
project's Hilbert chart and response-operator framework can discover a new
local nose semantic while suppressing known and non-local responses.

## Hypothesis

A direction is a useful nose-region candidate only if all of the following are
observed on identities that were not used to fit it:

1. generator response is concentrated in the nose ROI;
2. the response has a consistent polarity and spatial pattern across identities;
3. response cosine with gender, age, pose, glasses, smile, and candidate 00 is low;
4. traversal preserves identity, background, illumination, gaze, eye aperture,
   mouth state, and pose sufficiently well;
5. a nose-specific measurement (width, length, bridge/tip displacement, or
   nostril geometry) changes monotonically over a non-trivial local interval.

This run proposes anonymous candidates. It does not claim a nose-size semantic
until the last two conditions are measured in a separate numbered experiment.

## Two training-free branches

Both branches use the normalized Legendre basis, the sinh chart, transported
local tangents, and generator finite differences.

- `resefa_energy`: multi-anchor regional energy quotient. The numerator is
  mean nose-ROI structural response energy. The denominator penalizes response
  outside the ROI, global/low-frequency RGB response, background response, and
  response projections onto known semantics.
- `gdsa_coherence`: replaces the regional energy numerator with the squared
  mean response across training identities and keeps total nose energy in the
  denominator. This rewards a spatially coherent response shared across
  identities instead of any high-energy local change.

The ROI is a deliberately rough, fixed, soft ellipse on aligned FFHQ portraits.
This follows the paper's claim that precise segmentation is unnecessary while
making the experiment independent of a landmark detector.

## Split discipline

- training seeds build the generalized operators;
- selection seeds report candidate metrics and are the only permitted set for
  ranking or choosing a candidate for a later verification experiment;
- held-out seeds are evaluation only and must never be used to alter weights,
  candidate order, direction sign, or hyperparameters.

Every image and metric is retained. The program refuses to write into a
non-empty output directory.

## Run

From the repository root:

```bash
/home/rz/miniconda3/bin/conda run -n gdsa python \
  experiments_gdsa/09_nose_region_semantic_discovery/run.py
```

The default output directory is `outputs/`. Use a unique output directory for
every smoke test or ablation; never reuse or delete an earlier run.

