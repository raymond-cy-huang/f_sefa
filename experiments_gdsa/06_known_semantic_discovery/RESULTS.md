# Experiment 06 Results

## Completion

- Five targets: `smile`, `glasses`, `pose`, `gender`, `age`
- Eye close/open excluded from the benchmark
- Three training identities and ten disjoint held-out identities
- Lambda range: `-6, -4, -2, 0, 2, 4, 6`
- 700 individual images and 10 held-out comparison grids

## Held-out metrics

The target cosine uses the original SeFa response as its reference. It is
therefore a retention metric, not independent semantic ground truth.

| Semantic | Method | Target cosine | Cross-identity coherence | Other-known leakage | Lowfreq / structural |
|---|---|---:|---:|---:|---:|
| smile | baseline SeFa | 1.0000 | 0.1316 | 0.3383 | 4.6336 |
| smile | current method | 0.7761 | 0.1304 | 0.3884 | 2.3651 |
| glasses | baseline SeFa | 1.0000 | 0.0979 | 0.4469 | 2.3788 |
| glasses | current method | 0.9533 | 0.0983 | 0.4263 | 1.9955 |
| pose | baseline SeFa | 1.0000 | 0.1062 | 0.4701 | 1.7610 |
| pose | current method | 0.9598 | 0.1078 | 0.4937 | 1.7336 |
| gender | baseline SeFa | 1.0000 | 0.1039 | 0.3972 | 2.1766 |
| gender | current method | 0.8477 | 0.1087 | 0.3761 | 2.3495 |
| age | baseline SeFa | 1.0000 | 0.1023 | 0.5361 | 2.5864 |
| age | current method | 0.8370 | 0.1052 | 0.5295 | 2.8646 |

## Initial interpretation

The current method is more conservative than direct SeFa traversal. Visual
review of held-out grids shows substantially less identity, accessory, and
background drift, but also a smaller semantic step for several targets.

- `glasses` is the clearest favorable case: high target retention, slightly
  lower leakage, and lower nuisance.
- `pose` retains the target well and is slightly more coherent, but the visible
  pose range is smaller.
- `smile` strongly reduces low-frequency nuisance, while losing more target
  response and not reducing other-known leakage.
- `gender` and `age` become smoother and less identity-changing, but their
  nuisance ratios do not improve and their semantic strength is visibly lower.

The evidence does not support a blanket claim that the current method is
better. It supports a narrower claim: target-conditioned coherence optimization
can produce a more localized, less destructive traversal, most convincingly
for glasses and partially for pose, at the cost of semantic amplitude.

