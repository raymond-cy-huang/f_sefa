# Experiment 10: Landmark Multi-Region Nose Discovery

Experiment 09 showed that a broad fixed nose ellipse can score as local while
visibly changing eyes, expression, and nearby facial tone. Experiment 10 keeps
the training-free Hilbert/sinh response framework but defines the target and
nuisance regions independently for every identity using frozen 68-point face
landmarks.

For each center image, the nose is the target. Eyes, eyebrows, and mouth are
explicit nuisance regions. Masks are estimated once at the unedited image and
are held fixed for all finite differences, so detector motion cannot create a
false generator response. The two branches remain:

- regional energy quotient;
- cross-identity response-coherence quotient.

All candidates remain anonymous. A separate numbered experiment is required
to measure nose geometry along the traversal.

The output directory is immutable: the run refuses any non-empty destination.

