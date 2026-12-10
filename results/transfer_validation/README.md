# Frozen transfer validation

The Pick rule was copied unchanged from the spherical-mixture experiment. This evaluation uses uneven, elongated Student-t components and the standardized 57-feature Spambase matrix with known injected rows. The cases, thresholds, reference methods, and comparison criteria were fixed before the runs. [Protocol](protocol.md) · [Locked inputs and SHA-256 hashes](protocol_lock.json)

Transfer was partial. Pick improved clean elongated rare-cluster recovery and handled injected feature artifacts well at one start. It lost rare-cluster F1 against capped-greedy when the genuine rare group and diffuse plumes appeared together. Keep capped-greedy as the default and retain the frozen Pick result as evidence about the limits of this selector.

## Elongated, heavy-tailed mixtures

Each method has 54 single-start trials per case. The three-start comparison has 18 bundles per case. Pick uses the first trial in each bundle. The direct reference chooses the lowest final capped SSE among the three runs. The best direct column is the strongest mean among the three fixed direct reference methods for the given metric and budget.

| Scenario and metric | Pick, single | Best direct, single | Pick, three-start comparison | Best direct, three starts | True-mean start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean rare 2%, inlier ARI | 0.901 | 0.895 | 0.920 | 0.857 | 0.996 |
| Clean rare 2%, rare F1 | 0.519 | 0.390 | 0.611 | 0.225 | 1.000 |
| Rare 2% plus plumes 2%, inlier ARI | 0.979 | 0.986 | 0.968 | 0.989 | 0.996 |
| Rare 2% plus plumes 2%, rare F1 | 0.222 | 0.296 | 0.278 | 0.556 | 1.000 |
| Plumes 5%, inlier ARI | 0.975 | 0.942 | 0.974 | 0.977 | 0.991 |

On clean rare 2%, the enriched pool contained a rare row in all 54 trials. SSE pruning kept one every time and achieved F1 1.000. Pick chose SSE in 27 trials, while capped pruning alone averaged F1 0.038. This case transfers the earlier rare-pool advantage to unequal, elongated groups, while the selector still discards half of the successful starts.

On rare 2% plus plumes 2%, 50 of 54 enriched pools contained a rare row. SSE pruning kept a rare seed in 14 trials and also seeded a contaminant in 40. Pick kept a rare seed in 12 trials. True-mean Lloyd reached F1 1.000 on all six datasets. The failure occurs even though ordinary Lloyd can recover the rare cluster from a favorable start.

For three-start comparison on the clean rare case, Pick averaged 63.3 ms and the leading direct rare-F1 reference averaged 69.3 ms. On rare plus plumes, Pick averaged 67.0 ms versus 51.4 ms for the cap-8 capped-greedy reference that reached 0.556 F1. Pick passed four of five single-start tolerance checks and three of five three-start checks. Against cap-8 capped-greedy on matching single-start trials, Pick lost at least 0.10 ARI on 14 of 162 trials and at least 0.20 rare F1 on 25 of 108 rare trials.

## Spambase features with injected artifacts

The two contamination cases append 46 and 242 rows to the same 4,601 real observations. The email target is excluded. Clean-reference ARI measures agreement with the single fixed clean partition. The clean reference itself reached SSE 47.732 per point and converged. Fitting that reference is an evaluation setup cost. Outlier seed rates below count runs that seeded any known injected row.

| Case | Pick clean-reference ARI | Best direct ARI | Pick inlier SSE per point | Lowest direct inlier SSE per point | Pick vs cap-1 outlier-seeding runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean features | 0.540 | 0.421 | 47.819 | 48.223 | 0/54 vs 0/54 |
| 1% injected | 0.445 | 0.450 | 48.549 | 49.073 | 0/54 vs 3/54 |
| 5% injected | 0.401 | 0.304 | 51.271 | 52.659 | 0/54 vs 16/54 |

These single-start runs met all six Spambase tolerances. At 1% injection, Pick used SSE in 32/54 runs and chose starts without any injected rows. At 5%, it used the capped branch in all 54 runs, so the gain there came from capped pruning on the enriched pool. Pick took roughly 246–269 ms per start across these cases. The single-start direct reference with best ARI took 195–222 ms.

| Case | Pick clean-reference ARI | Best three-start direct ARI | Pick inlier SSE per point | Lowest three-start direct inlier SSE per point | Pick vs best-ARI direct time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean features | 0.630 | 0.558 | 47.734 | 47.817 | 227 vs 650 ms |
| 1% injected | 0.475 | 0.531 | 48.413 | 48.248 | 263 vs 688 ms |
| 5% injected | 0.366 | 0.456 | 51.013 | 52.143 | 231 vs 604 ms |

Pick remained within the 5% SSE tolerance in all three cases, and the slower three-start references agreed more closely with the clean partition on the two contaminated cases. In both contamination cases the best-ARI reference took about 2.6 times as long as Pick. These results cover one real feature matrix with controlled injections. The six seeds vary the injected rows and randomized starts.

## Replay and raw results

```powershell
python -m kmeans_bench configs/robustness/transfer_elongated.json --output results/replay/transfer_elongated
python -m kmeans_bench configs/robustness/transfer_spambase.json --output results/replay/transfer_spambase
python experiments/robustness/analyze_transfer.py
```

The analysis command reads the recorded stages below and validates the locked files. The historical strong compact and mirrored cases remain in their [separate ambiguity audit](../pool_pick/README.md#separate-ambiguity-audit).

| Stage | Run records | Raw runs | Summary | Provenance |
| --- | ---: | --- | --- | --- |
| Elongated Student-t mixtures | 1,152 | [Runs](elongated/runs.csv) | [Means](elongated/summary.csv) | [Metadata](elongated/metadata.json) |
| Spambase feature injections | 1,134 | [Runs](spambase/runs.csv) | [Means](spambase/summary.csv) | [Metadata](spambase/metadata.json) |

[One- and three-start comparisons](transfer_summary.csv) · [Tolerance checks](transfer_checks.csv) · [Synthetic large losses](synthetic_large_losses.csv)
