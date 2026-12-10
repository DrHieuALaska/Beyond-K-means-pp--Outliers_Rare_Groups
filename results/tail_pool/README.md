# Local-support proposals for rare-cluster recovery

One local-support draw improved rare-group coverage in both target cases. With SSE pruning, it brought clean rare 1% F1 from 0.775 to 0.963 and brought both unequal-mass compact cases to approximately 1.000. The same SSE arm dropped to 0.617 ARI on severe diffuse contamination. The enriched pool is a candidate-generation component. A seeder using it still needs a pruning objective that handles both genuine rare groups and diffuse tails.

## Experiment

The previous pilot missed many rare groups during candidate generation. This experiment changes how the final one or two rows enter the 15-row pool. Each control shares the same random prefix with its enriched pool on each trial. All methods fit five centers using ordinary Lloyd.

For a local-support proposal, take the 256 available rows farthest from their nearest pool candidate, or all available rows if fewer remain. For each of those rows compute the squared distance to its 12th nearest neighbor within that set, or its farthest neighbor in smaller sets. Pick the row with the highest ratio of squared distance to the current pool to that squared neighbor distance. The denominator has a floor of `s`, the median squared residual of a short capped-greedy fit. A far row surrounded by nearby points can therefore outrank an isolated point. The benchmark counts the pairwise distances used in the proposal as seeding work. [Pool implementation](../../src/kmeans_bench/initialization/pool.py)

The pilot compares full SSE, a constant squared-loss cap of `4s`, and the previous coherence-dependent cap of `16s` for rows in a coherent cell and `4s` for the others. Each pruning objective operates on both the original and enriched pools. The direct references are capped-greedy caps 1 and 8 and non-greedy capped k-means++ cap 8. Vanilla k-means++ and Lloyd from true inlier means are also recorded.

The [selection script](../../experiments/robustness/select_tail_pool.py) maximizes the lower pool-coverage rate across the two 1% rare targets, then favors higher average coverage and fewer replacement draws. Calibration used dataset seeds 8601–8604. Both replacement counts found a genuine rare row in 20/20 pools on both target cases. The original pool found one in 5/20 on clean rare 1% and 4/20 on rare 1% plus diffuse 1%. One replacement won the tie. Held-out recovery uses seeds 8701–8708. The separate alert audit uses 8801–8808 and keeps the existing alert rule fixed. [Calibration selection](calibration_selection.csv)

## Held-out recovery

Each stochastic method has 80 trials per case, drawn from eight datasets. The best direct columns use the highest mean among the three capped references for the given case and metric. Within a trial, all three pruning objectives share their respective candidate rows.

| Scenario | Best direct ARI | Original SSE | Enriched SSE | Original constant cap | Enriched constant cap | Enriched coherent cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean, 2D | 0.962 | 0.969 | 0.969 | 0.969 | 0.969 | 0.969 |
| Clean, 30D | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Single outlier at 10 radii, 2D | 0.965 | 0.969 | 0.969 | 0.969 | 0.969 | 0.969 |
| Diffuse 5% at 16 radii, 2D | 0.862 | 0.722 | 0.617 | 0.964 | 0.961 | 0.961 |
| Diffuse 5% at 10 radii, 15D | 0.955 | 0.997 | 0.997 | 0.995 | 0.992 | 0.992 |
| Clean rare 1%, separation 6 radii | 0.949 | 0.966 | 0.985 | 0.940 | 0.942 | 0.943 |
| Rare 1% with diffuse 1% | 0.951 | 0.950 | 0.960 | 0.932 | 0.930 | 0.934 |
| Rare 5% with compact 1% | 0.972 | 0.983 | 0.988 | 0.954 | 0.949 | 0.960 |
| Rare 5% with smaller mirrored 1% | 0.979 | 0.982 | 0.988 | 0.954 | 0.955 | 0.964 |

| Rare case | Original → enriched pool coverage | Original → enriched SSE kept rare seed | Best direct F1 | Original → enriched SSE F1 | Enriched constant-cap F1 | Enriched coherent-cap F1 | True-mean start F1 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| Clean rare 1%, separation 6 radii | 20 → 80 | 19 → 75 | 0.613 | 0.775 → 0.963 | 0.538 | 0.550 | 1.000 |
| Rare 1% with diffuse 1% | 23 → 74 | 12 → 41 | 0.180 | 0.165 → 0.188 | 0.110 | 0.100 | 0.332 |
| Rare 5% with compact 1% | 64 → 80 | 64 → 80 | 0.900 | 0.925 → 1.000 | 0.650 | 0.737 | 1.000 |
| Rare 5% with smaller mirrored 1% | 63 → 80 | 63 → 80 | 0.875 | 0.912 → 1.000 | 0.537 | 0.662 | 1.000 |

Coverage and seed counts are out of 80. The last two rows compare 250 genuine rare rows with 51 contaminant rows. The equal-mass mirrored case is in the separate audit.

- **Clean rare 1%.** SSE pruning with the new draw improves F1 by +0.188 over SSE pruning on the original pool, with a 95% paired bootstrap interval of [+0.100, +0.275]. All 75 enriched SSE runs that kept a rare seed attained F1 1.000. Both enriched capped arms pruned every rare seed, even with a rare row in all 80 pools.
- **Rare 1% plus diffuse 1%.** The same paired F1 gain is +0.022 [−0.024, +0.080]. The enriched SSE arm seeded the rare group in 41 runs, whose mean F1 was 0.256. Lloyd from the true inlier means lost the rare group completely on five of eight datasets, with mean F1 0.332. A seed on a true rare row can help, while the ordinary Lloyd objective still pulls centers toward contaminants.
- **Severe diffuse 5%, 2D.** The replacement row was an outlier in all 80 pools. SSE pruning kept at least one outlier among the five seeds in all 80 trials. The constant-cap arm kept zero outlier seeds and retained 0.961 ARI.

The intervals resample the eight dataset-level means of paired trial differences. With the previous pilot's tolerances of 0.02 ARI and 0.03 rare F1 from the best direct mean, enriched SSE met 8/9 ARI and 4/4 F1 checks. The enriched constant cap met 6/9 and 0/4. The enriched coherent cap met 9/9 and 0/4. Relative to fixed direct baselines chosen on calibration for each case and metric, enriched SSE lost at least 0.10 ARI in 71/720 paired trials and at least 0.20 rare F1 in 11/320 rare trials.

### Compute

One replacement computes 32,640 pair distances. Average seeding distance evaluations increased from 76,133 to 108,773. For SSE pruning, mean end-to-end time including amortized scale setup was 17.19 ms with the replacement and 16.59 ms with the original pool. Single-start capped-greedy caps 1 and 8 averaged 10.08 and 8.15 ms per fit.

As a follow-up on the saved runs, group starts in consecutive pairs within each dataset. Select the better direct fit by final SSE capped at the shared `4s`. Compare it with the first enriched start in each pair, charging both direct runs and the amortized scale setup. On clean rare 1%, the enriched SSE arm achieved 0.975 F1 at 12.47 ms versus 0.400 at 14.07 ms for the strongest two-start direct reference. On severe diffuse 5% in 2D, the enriched constant cap reached 0.961 ARI at 31.23 ms versus 0.931 at 32.37 ms for two capped-greedy cap-1 starts. These timings describe this recording and vary with the case and machine.

## Separate ambiguity audit

The alert reads the candidate pool before pruning, so the audit runs one fit per pool type per trial. The five compact and mirrored cases contribute only to the audit. The two clean controls show how often the same rule raises a false alarm. Each count below is out of 80.

| Scenario | Original → enriched pool contains contaminant | Original → enriched alerts | Original → enriched alerts citing a contaminant |
| --- | --- | --- | --- |
| Compact 5%, 10 radii | 66 → 80 | 12 → 20 | 12 → 20 |
| Compact 10%, 10 radii | 80 → 80 | 12 → 27 | 12 → 25 |
| Equal-mass mirrored 5% | 58 → 79 | 23 → 24 | 17 → 14 |
| Equal-mass mirrored 1%, separation 6 radii | 21 → 54 | 10 → 11 | 0 → 0 |
| Rare 1% with larger mirrored 10% | 78 → 80 | 22 → 28 | 18 → 22 |
| Clean, 2D | 0 → 0 | 25 → 29 | 0 → 0 |
| Clean, 30D | 0 → 0 | 0 → 2 | 0 → 0 |

The replacement draw made the contaminant much more visible in the mirrored pools, while the alert fired only slightly more often. In matched rare 1%, the enriched pool contained contamination in 54 trials and zero alerts included a representative from that contaminant. The current alert remains an experimental diagnostic.

## Reproduce and inspect

Run from the project root in the benchmark environment.

```powershell
python -m kmeans_bench configs/robustness/tail_pool_calibration.json --output results/replay/tail_calibration
python -m kmeans_bench configs/robustness/tail_pool_heldout.json --output results/replay/tail_heldout
python -m kmeans_bench configs/robustness/tail_pool_ambiguity.json --output results/replay/tail_ambiguity
```

| Stage | Fits | Raw runs | Summary | Paired pool deltas | Provenance |
| --- | ---: | --- | --- | --- | --- |
| Calibration | 2,376 | [Runs](calibration/runs.csv) | [Summary](calibration/summary.csv) | [Deltas](calibration/pool_deltas.csv) | [Metadata](calibration/metadata.json) |
| Held-out recovery | 7,272 | [Runs](heldout/runs.csv) | [Summary](heldout/summary.csv) | [Deltas](heldout/pool_deltas.csv) | [Metadata](heldout/metadata.json) |
| Ambiguity audit | 1,176 | [Runs](ambiguity/runs.csv) | [Summary](ambiguity/summary.csv) | [Deltas](ambiguity/pool_deltas.csv) | [Metadata](ambiguity/metadata.json) |
