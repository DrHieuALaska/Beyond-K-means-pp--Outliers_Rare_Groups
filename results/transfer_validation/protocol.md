# Frozen transfer validation protocol

The original spherical-mixture benchmark, including the prior Pick holdout, is development evidence. Freeze the implementation and rule from `pool_pick_heldout.json`. Pick uses one local-support proposal in a 15-row pool, a squared pruning cap of `4s`, separation `4 * sqrt(s)`, minimum inner support 0.2%, and the existing 35% inner-to-outer neighbor requirement. Keep both branch fits as controls and use ordinary Lloyd.

## Validation cases

| Family | Cases | Measurements |
| --- | --- | --- |
| Unequal, elongated Student-t components | Clean rare 2% in 4D, rare 2% with diffuse plumes 2% in 4D, and diffuse plumes 5% in 4D | Inlier ARI and rare F1, plus Lloyd from true means |
| Spambase features with known injected contaminants | Clean, 1% injected rows, and 5% injected rows | Inlier SSE per point, ARI against a fixed clean clustering, and outlier-seeding rate |

The synthetic generator has uneven component weights, different axis spreads and orientations, and heavier tails. It generates two widening remote plumes with varying radii. Spambase uses all 4,601 standardized rows and 57 features. Each injected row has one coordinate above the clean maximum by 3–7 reference RMS radii and a noisy median background. The clean clustering is the lowest-SSE fit from 16 fixed vanilla k-means++ starts, evaluated once on the original standardized rows. Spambase's email target is excluded. Agreement with the clean clustering measures stability relative to that reference.

Use six dataset seeds and nine starts per stochastic method in each scenario. Transfer using Spambase varies the injections and starts around one fixed empirical feature matrix. The historical equal-mass mirror and strong compact cases remain in their separate ambiguity audit.

## Comparison

Compare Pick and both individual pool branches with capped-greedy caps 1 and 8 and non-greedy capped k-means++ cap 8. Show single-start results and compare Pick with three-start references, given the measured Pick cost in development. For the second comparison, partition trials into consecutive triples within each dataset seed. Use the first Pick start and the direct fit with lowest final SSE under the shared `4s` scoring cutoff. Charge all three direct starts and each method's share of scale setup. Report actual wall time and distance counts.

Use 0.02 ARI and 0.03 rare-F1 tolerances on synthetic cases and look for at least one rare-F1 gain of 0.03. Record paired large losses of at least 0.10 ARI or 0.20 rare F1 versus capped-greedy cap 8 at one start. On injected Spambase, check whether clean-reference ARI is within 0.02 of the best reference mean and mean inlier SSE per point within 5% of the lowest reference mean. Also report the outlier-seeding rate. Assess synthetic and Spambase metrics separately because their reference partitions have different meanings.

Keep the rule, cases, and criteria fixed for this evaluation. Any later changes require a separate confirmation suite.
