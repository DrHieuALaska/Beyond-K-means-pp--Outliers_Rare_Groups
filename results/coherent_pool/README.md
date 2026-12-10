# Coherent-cell pruning and ambiguity alerts

Keep capped-greedy as the main reference. The coherence-dependent loss cap passed all nine mean ARI checks, but missed the rare-F1 tolerance in every recovery case with a rare group. Constant-cap pruning is worth retaining as a baseline for severe diffuse contamination. The alert is too unreliable to use as the pipeline's uncertainty signal.

## Protocol

Every fit uses five centers and ordinary Lloyd. For recovery, we test clean data, an isolated outlier, diffuse contamination, and two rare-group cases with 250 genuine rare rows and 51 compact contaminant rows. The latter cases test unequal support under both tighter compact contamination and equal-spread mirrored geometry. The 250 and 51 counts have the same denominator of 5,051 rows. Smaller contaminant mass leaves room for improvement, while separation and spread still affect the fit. Equal-mass mirrored cases, compact contamination of at least 5%, and a contaminant larger than the rare group are reserved for the alert audit.

All pool arms use the same 15 candidate rows per trial. Let `s` be the median squared residual from a capped-greedy cap-8 start and up to five Lloyd updates. Each row is assigned to its nearest pool candidate. A cell is coherent if it has at least five rows and at least 90% lie within distance `2 * sqrt(s)` of its candidate. Backward pruning compares full SSE, a constant squared-loss cap of `4s`, and a cap that rises to `16s`, `32s`, or `64s` for rows in coherent cells. The three capped direct references are capped-greedy caps 1 and 8 and non-greedy capped k-means++ cap 8. Vanilla k-means++ and true-mean starts are also recorded.

Calibration used seeds 8401–8404 with five starts for each stochastic arm per dataset. The [selection script](../../experiments/robustness/select_coherent_pool.py) minimizes the sum of shortfalls beyond 0.02 in inlier ARI and 0.03 in rare F1 relative to the best mean among the three direct references for each case and metric. It breaks ties by favoring higher mean F1 on the two prespecified 1% rare cases and then the lower cap. The 16× cap had the smallest excess shortfall and missed two of 13 calibration checks. Recovery and ambiguity evaluation used new data seeds 8501–8508 with ten starts per arm per dataset. The alert rule is fixed across stages. [Calibration selection](calibration_selection.csv)

## Held-out recovery

The reference columns show the strongest direct **mean** per case and metric. The reference method can differ between metrics. Each stochastic mean covers 80 trials, and each true-mean diagnostic covers eight datasets.

| Scenario | Best direct ARI | SSE-pool ARI | Constant-cap ARI | Coherent-cap ARI | ARI from true means |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, 2D | 0.961 | 0.969 | 0.969 | 0.969 | 0.969 |
| Clean, 30D | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 |
| Single outlier at 10 radii, 2D | 0.969 | 0.969 | 0.969 | 0.969 | 0.969 |
| Diffuse 5% at 16 radii, 2D | 0.841 | 0.736 | **0.967** | **0.967** | 0.967 |
| Diffuse 5% at 10 radii, 15D | 0.959 | 1.000 | 0.997 | 0.997 | 1.000 |
| Clean rare 1%, separation 6 radii | 0.948 | 0.961 | 0.934 | 0.930 | 0.988 |
| Rare 1% with diffuse 1% | 0.952 | 0.961 | 0.936 | 0.935 | 0.982 |
| Rare 5% with compact 1% | 0.972 | 0.981 | 0.956 | 0.966 | 0.987 |
| Rare 5% with smaller mirrored 1% | 0.979 | 0.985 | 0.950 | 0.966 | 0.988 |

| Scenario | Best direct rare F1 | SSE-pool rare F1 | Constant-cap rare F1 | Coherent-cap rare F1 | Rare F1 from true means |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean rare 1%, separation 6 radii | 0.613 | **0.738** | 0.475 | 0.438 | 1.000 |
| Rare 1% with diffuse 1% | 0.343 | 0.333 | 0.249 | 0.269 | 0.638 |
| Rare 5% with compact 1% | 0.912 | 0.925 | 0.700 | 0.788 | 1.000 |
| Rare 5% with smaller mirrored 1% | 0.875 | **0.963** | 0.488 | 0.700 | 1.000 |

The coherent cap partly repaired constant-cap pruning in both 250-vs-51 cases. It kept at least one rare seed in 27 and 29 of 80 runs, respectively, versus 0 and 2 with the constant cap. SSE pruning on the same pools kept a rare seed in 64 and 65 runs and had higher rare F1 on both cases. In the clean 1% case, only 23 of 80 pools contained a rare row. SSE pruning retained a rare seed in 22 of those pools, and neither cap retained one. Both pool construction and pruning limit rare recovery. The true-mean start achieved F1 1.000 on the clean rare case and only 0.638 on rare plus diffuse, so even a favorable initialization can lose part of the rare group during ordinary Lloyd.

Using the best reference on calibration to choose a fixed comparison per case and metric, 22 of 720 held-out trials had an ARI loss of at least 0.10, and 73 of 320 rare trials had a rare-F1 loss of at least 0.20. The alert missed 19 and 68 of those losses, respectively. On clean rare 1%, the coherent cap's paired rare-F1 change versus calibration-selected capped-greedy cap 8 was −0.163, with a dataset-seed bootstrap 95% interval of [−0.238, −0.088]. On rare 1% plus diffuse 1%, the paired change versus cap 1 was −0.075 [−0.158, +0.010]. The bootstrap averages the paired differences within each of eight dataset seeds, then resamples those eight means.

### Compute and two-start comparison

The coherent cap averaged 15.57 ms per fit, including its share of scale setup and the new alert. Capped-greedy caps 1 and 8 averaged 7.09 and 6.21 ms. Mean distance evaluations were 316k for the coherent cap versus 341k and 317k for the two references. Distance counts omit the work of searching over cached costs during pruning.

As a follow-up on the recorded trials, form consecutive pairs of starts within each case and dataset seed. Select the better direct fit in each pair by final SSE capped at the shared `4s`. The pool arm uses the first start in each pair. Sum both direct fit times and charge the shared scale setup once per dataset, amortized over five pairs. Across nine cases the pool arm averages 15.29 ms and two-start capped-greedy averages 15.18 ms for cap 1 and 13.43 ms for cap 8. Times vary by scenario.

On the 2D diffuse 5% case, the constant-cap and coherent-cap pools both retain 0.967 ARI. Two-start capped-greedy cap 1 reaches 0.907 ARI at 15.35 ms versus 12.22 ms for the constant-cap pool. The coherent cap's paired gain over those two starts is +0.060 ARI, with a 95% interval of [+0.035, +0.090]. On the two 250-vs-51 recovery cases, two cap-8 capped-greedy starts reach F1 0.975 and 1.000 in 8.92 and 10.57 ms. The coherent cap reaches 0.750 and 0.675 in 16.39 and 17.27 ms on the paired subsets. The shared capped-SSE restart score selected F1 0.425 on clean rare 1% for capped-greedy cap 1, versus 0.613 over its individual starts. SSE-pool F1 was 0.775 on the paired subset.

## Ambiguity audit

The alert examines the full pool before pruning. Coherent candidate cells within `2 * sqrt(s)` are linked into groups. If there are more than five groups, it compares the extra groups with the fifth-ranked group by assigned row count. A competitor must have at least ten assigned rows and meet either a 4% total-mass threshold or 75% of the fifth group's mass. The alert records representative candidate rows from the competing groups. Reported rare and outlier origins are evaluation diagnostics. Pool selection and the alert use geometry and counts alone.

| Scenario | Genuine rare / contaminant rows | Pool has contaminant | Any alert | Alert includes contaminant |
| --- | ---: | ---: | ---: | ---: |
| Compact 5%, 10 radii | — / 263 | 62/80 | 7/80 | 7/80 |
| Compact 10%, 10 radii | — / 556 | 75/80 | 28/80 | 26/80 |
| `rare_5pct_matched` | 250 / 250 | 57/80 | 22/80 | 12/80 |
| Matched rare 1%, separation 6 radii | 50 / 50 | 23/80 | 5/80 | 0/80 |
| Rare 1% with larger mirrored 10% | 50 / 556 | 72/80 | 22/80 | 20/80 |

Count each shared pool once. The alert fired on 84/400 auditor trials and 20/80 clean 2D trials. Missing or splitting a genuine group in the pool can change whether the sixth group is visible. Seeing a contaminant candidate alone did little for alert recall on compact 5%, where only eight pools showed more than five coherent groups. In that same case, fitting from known inlier means gave 0.723 ARI under ordinary Lloyd. Equal-mass mirrored cases have an exchangeable geometric role for the two groups. Their inlier ARI and F1 are recorded as diagnostics and were excluded from model selection.

## Reproduce and inspect

Run these commands from the project root in the benchmark environment.

```powershell
python -m kmeans_bench configs/robustness/coherent_pool_calibration.json --output results/replay/coherent_calibration
python -m kmeans_bench configs/robustness/coherent_pool_heldout.json --output results/replay/coherent_heldout
python -m kmeans_bench configs/robustness/coherent_pool_ambiguity.json --output results/replay/coherent_ambiguity
```

| Stage | Fits | Raw runs | Summary | Shared-pool deltas | Provenance |
| --- | ---: | --- | --- | --- | --- |
| Calibration | 1,656 | [Runs](calibration/runs.csv) | [Summary](calibration/summary.csv) | [Deltas](calibration/pool_deltas.csv) | [Metadata](calibration/metadata.json) |
| Held-out recovery | 5,112 | [Runs](heldout/runs.csv) | [Summary](heldout/summary.csv) | [Deltas](heldout/pool_deltas.csv) | [Metadata](heldout/metadata.json) |
| Ambiguity audit | 2,840 | [Runs](ambiguity/runs.csv) | [Summary](ambiguity/summary.csv) | [Deltas](ambiguity/pool_deltas.csv) | [Metadata](ambiguity/metadata.json) |
