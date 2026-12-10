# Pick selector for enriched-pool k-means

The two-branch prototype is executable. The frozen selector improved clean rare-cluster recovery against capped-greedy, but missed five of seven rare-F1 tolerances and two of thirteen ARI tolerances on held-out data. Capped-greedy remains the default. Both enriched pruning branches remain useful controls.

## Protocol

Each trial builds a 15-row pool with one local-support draw and prunes the same pool twice. One branch prunes by full SSE. The other uses a squared-loss cap of `4s`, where `s` is the median squared residual from the short capped-greedy fit. Pick chooses one of the two starting center sets before ordinary Lloyd. The benchmark records both branch fits as controls. A Pick run pays for the shared pool, both prunings, the decision, and one Lloyd fit. [Enriched-pool protocol](../tail_pool/README.md)

Pick calls a candidate distinct when its distance from every center in the other branch reaches a configured multiple of `sqrt(s)`. For such a candidate, count its neighbors within `sqrt(s)` and `2 * sqrt(s)`. It has local support if its inner count is at least eight, at least a configured fraction of all rows, and at least 35% of its outer count. Pick uses SSE if it adds at least one distinct center, all distinct SSE centers have local support, and SSE leaves no distinct supported center from the capped start uncovered. The constant-cap branch handles the remaining decisions. The evidence comes from the cached pool distances. [Selector implementation](../../src/kmeans_bench/initialization/pick.py)

Calibration crosses separation thresholds 2.5, 3.25, and 4 with inner support fractions 0.2%, 0.3%, 0.4%, and 0.6% on seeds 8901–8904. The script minimizes excess shortfall beyond 0.02 inlier ARI and 0.03 rare F1 versus the strongest capped-reference mean on each case. Ties favor smaller worst shortfall, higher mean F1 on the two 1% rare cases, and fewer SSE switches. The held-out stage uses seeds 9001–9008 and 12 trials for each stochastic method. In addition to the nine prior recovery scenarios, it includes four new geometries, with 3D or 5D combinations of rare groups, compact contamination smaller than the rare group, and diffuse contamination. The separate ambiguity audit uses seeds 9101–9108 and the existing alert. [Selection script](../../experiments/robustness/select_pool_pick.py)

The experimental gate is proximity to the direct capped references on the case means, a rare-F1 improvement of at least 0.03 on a recoverable case, and a check of severe paired losses. Severe means a drop of at least 0.10 ARI or 0.20 rare F1 on matching trials against capped-greedy cap 8. We also compare two- and three-start direct runs at measured wall time. The larger compact and equal-mass mirrored cases inform the alert audit only.

Calibration selected separation **4** and inner support **0.2%**, roughly 10–11 nearby rows for these dataset sizes. The rule used the SSE branch on about 27% of calibration trials. It missed three of thirteen mean tolerances, including both inlier ARI and rare F1 when the 5% rare cluster competed with the smaller 1% mirrored contaminant. [Calibration table](calibration_selection.csv)

## Held-out recovery

Each stochastic method has 96 trials per scenario. The best direct mean for each metric is taken across capped-greedy caps 1 and 8 and non-greedy capped k-means++ cap 8. The last four rows are geometries withheld from calibration. The raw file records both branch fits and the selected fit for each trial.

| Scenario | Best direct ARI | Enriched SSE ARI | Enriched capped ARI | Pick ARI | Pick chose SSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, 2D | 0.963 | 0.970 | 0.966 | 0.966 | 0/96 |
| Clean, 30D | 0.988 | 1.000 | 1.000 | 1.000 | 0/96 |
| Single outlier, 2D | 0.970 | 0.970 | 0.970 | 0.970 | 0/96 |
| Diffuse 5% at 16 radii, 2D | 0.817 | 0.629 | 0.965 | 0.821 | 48/96 |
| Diffuse 5% at 10 radii, 15D | 0.949 | 0.998 | 0.998 | 0.998 | 0/96 |
| Clean rare 1%, separation 6 radii | 0.951 | 0.987 | 0.935 | 0.966 | 49/96 |
| Rare 1% with diffuse 1% | 0.959 | 0.968 | 0.953 | 0.960 | 23/96 |
| Rare 5% with compact 1% | 0.975 | 0.988 | 0.955 | 0.969 | 47/96 |
| Rare 5% with smaller mirrored 1% | 0.978 | 0.989 | 0.956 | 0.971 | 47/96 |
| Clean rare 2%, separation 5 radii, 5D | 0.973 | 1.000 | 0.950 | 0.952 | 3/96 |
| Rare 1.5% with diffuse 2%, 3D | 0.975 | 0.999 | 0.963 | 0.965 | 7/96 |
| Rare 4% with compact 0.5%, 5D | 0.980 | 0.989 | 0.941 | 0.946 | 26/96 |
| Diffuse 3% at 12 radii, 5D | 0.977 | 1.000 | 1.000 | 1.000 | 0/96 |

| Rare scenario | Best direct F1 | Enriched SSE F1 | Enriched capped F1 | Pick F1 | True-mean F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean rare 1%, separation 6 radii | 0.635 | 0.990 | 0.479 | 0.781 | 1.000 |
| Rare 1% with diffuse 1% | 0.438 | 0.508 | 0.381 | 0.457 | 0.795 |
| Rare 5% with compact 1% | 0.875 | 1.000 | 0.688 | 0.823 | 1.000 |
| Rare 5% with smaller mirrored 1% | 0.844 | 0.990 | 0.552 | 0.750 | 1.000 |
| Clean rare 2%, separation 5 radii, 5D | 0.760 | 1.000 | 0.552 | 0.573 | 1.000 |
| Rare 1.5% with diffuse 2%, 3D | 0.625 | 1.000 | 0.541 | 0.562 | 1.000 |
| Rare 4% with compact 0.5%, 5D | 0.781 | 0.781 | 0.531 | 0.459 | 1.000 |

Pick passed **11/13 ARI** and **2/7 rare-F1** checks, versus 12/13 and 7/7 for enriched SSE and 9/13 and 0/7 for enriched capped pruning. On clean rare 1%, Pick gained **+0.146 F1** against capped-greedy cap 8. The paired 95% dataset-seed bootstrap interval was [+0.000, +0.302]. On rare 1% plus diffuse 1%, the gain was +0.019 [−0.070, +0.118]. Intervals resample the eight dataset-level means. Across all cases, 103/1,248 paired trials lost at least 0.10 ARI against cap 8, and 162/672 rare trials lost at least 0.20 F1.

Two checks explain much of the failure. In severe diffuse 5%, all 48 switches to SSE seeded an outlier whose local neighborhood passed the support rule. In the unseen clean 2% rare case in 5D, 90 of 96 trials had enough inner neighbors but rejected SSE because the inner count was less than 35% of the outer count. SSE recovered the rare group on every trial. These cases show that the same support thresholds can accept a dense patch of diffuse contamination and reject a genuine higher-dimensional group.

### Compute comparison

Pick averaged **55.6 ms** per trial with 364k distance evaluations, versus 20.0 ms and 361k for one cap-1 capped-greedy run and 16.1 ms and 317k for one cap-8 run. The local support calculation and decision averaged 0.6 ms. Distance counts exclude searching cached pruning costs, so the wall-time cost of both prunings matters.

For a comparison at closer wall time, group consecutive starts in twos or threes within each dataset. Pick uses the first trial in each group. The direct reference chooses the fit with lowest final SSE capped at the shared `4s` and pays for all its starts plus amortized scale setup. In the three-start comparison, average times across cases were 56.3 ms for Pick, 62.7 ms for three cap-1 starts, and 50.8 ms for three cap-8 starts. On the severe 2D diffuse case, Pick reached 0.838 ARI at 52.7 ms, while three cap-1 starts reached 0.892 at 61.3 ms. On unseen clean rare 2% in 5D, Pick reached 0.469 F1 at 90.9 ms, while three cap-8 starts reached 1.000 at 77.7 ms. On the clean 1% rare case, Pick retained its advantage with 0.719 F1 at 69.1 ms. These timings describe this recording.

## Separate ambiguity audit

The existing alert ran on the same enriched pool for both branches. The alert counts therefore refer to 80 distinct pools per scenario. Calibration used the recovery cases. The two clean cases in this audit are false-alarm controls.

| Scenario | Pick chose SSE | Any alert | Alert identifies a contaminant candidate |
| --- | ---: | ---: | ---: |
| Compact 5%, 10 radii | 74/80 | 13/80 | 11/80 |
| Compact 10%, 10 radii | 58/80 | 25/80 | 24/80 |
| Equal-mass mirrored 5% | 8/80 | 36/80 | 22/80 |
| Equal-mass mirrored 1%, separation 6 radii | 51/80 | 7/80 | 0/80 |
| Rare 1% with larger mirrored 10% | 0/80 | 30/80 | 24/80 |
| Clean, 2D | 0/80 | 35/80 | 0/80 |
| Clean, 30D | 0/80 | 4/80 | 0/80 |

The compact 5% case switched to SSE on 74 trials. The existing alert fired on 13. That low coverage limits the alert to diagnostic use.

## Replay

```powershell
python -m kmeans_bench configs/robustness/pool_pick_calibration.json --output results/replay/pick_calibration
python -m kmeans_bench configs/robustness/pool_pick_heldout.json --output results/replay/pick_heldout
python -m kmeans_bench configs/robustness/pool_pick_ambiguity.json --output results/replay/pick_ambiguity
```

The benchmark saved 14,500 run rows from 10,100 evaluated Lloyd fits. Pick rows reuse the exact fit of the selected branch and record the cost of running the selector.

| Stage | Run rows | Raw runs | Means | Paired branch deltas | Provenance |
| --- | ---: | --- | --- | --- | --- |
| Calibration | 3,924 | [Runs](calibration/runs.csv) | [Summary](calibration/summary.csv) | [Deltas](calibration/pool_deltas.csv) | [Metadata](calibration/metadata.json) |
| Held-out recovery | 8,840 | [Runs](heldout/runs.csv) | [Summary](heldout/summary.csv) | [Deltas](heldout/pool_deltas.csv) | [Metadata](heldout/metadata.json) |
| Ambiguity audit | 1,736 | [Runs](ambiguity/runs.csv) | [Summary](ambiguity/summary.csv) | [Deltas](ambiguity/pool_deltas.csv) | [Metadata](ambiguity/metadata.json) |
