# Pool-pruning pilot

This experiment tests the candidate pool and pruning stages on ten scenarios from the robustness grid. The same trial seed produces identical candidate rows for SSE and capped SSE pruning. Each arm uses 10 or 15 distinct rows, starting uniformly and then cycling through capped D² with factors 1, 2, and 8 followed by another uniform draw. The 10-row pool is a prefix of the 15-row pool. Pruning removes the center with the smallest increase in the current objective until five remain.

| Stage | Dataset seeds | Starts | Fits | Files |
| --- | --- | ---: | ---: | --- |
| Calibration | 8101–8104 | 5 per method and dataset | 2,240 | [Runs](calibration/runs.csv) · [Summary](calibration/summary.csv) · [Cutoff comparison](cutoff_selection.csv) |
| Held-out evaluation | 8201–8208 | 10 per method and dataset | 14,560 | [Runs](heldout/runs.csv) · [Summary](heldout/summary.csv) · [Direct paired changes](heldout/pool_deltas.csv) |

## Cutoff calibration

On each dataset, a fixed cap-8 greedy start and up to five Lloyd updates give a median squared residual `s`. The pruning cutoff is `tau = multiplier × s`, fixed across restarts. The scale estimate uses feature values. Dataset labels measure recovery and inform selection of the multiplier on the calibration split.

The selection rule maximizes ARI on the 5% compact case, averaged over both pool sizes, subject to losses versus same-pool SSE of at most 0.02 ARI on clean 30D and 0.03 mean F1 across the six rare-group cases. The fallback minimizes the sum of losses beyond those tolerances, then uses compact ARI to break ties. The cutoff of **4 × s** had the smallest shortfall. None of the candidates met both tolerances.

| Cutoff multiplier | Compact ARI | Clean 30D ARI change | Mean rare F1 change |
| ---: | ---: | ---: | ---: |
| 0.5 | 0.722 | −0.150 | −0.0304 |
| 1 | 0.721 | −0.096 | −0.104 |
| 2 | 0.722 | −0.063 | −0.105 |
| **4** | **0.721** | **−0.007** | **−0.130** |

## Held-out protocol

Each starting center set goes through ordinary Lloyd and 5% trimmed Lloyd with a common 300-update limit. Trimmed Lloyd keeps the closest 95% of rows by residual at each update and returns nearest-center assignments for every row. Inlier ARI and rare F1 use the full set of genuine rows, including trimmed ones. At each trial, the two optimizers share the same starting centers. The true-mean diagnostic uses one start per dataset for each optimizer.

The benchmark records whether a genuine rare row is in the pool, whether it is chosen as a seed after pruning, and what rare F1 and rare-point retention result after fitting. The ambiguity rule flags a discarded cell with at least five rows, at least 90% of its assigned points within `2√s`, and at least `4√s` between its candidate and the closest kept candidate. This rule records ambiguity and leaves center choice to the pruning objective. Labels identify flagged candidates as rare or contaminated during evaluation.

Distance counts include pool generation and optimizer assignments. Backward pruning reuses the distance matrix, and its work appears in runtime. A capped method's amortized time and distance counts include its share of the one-time cutoff setup per dataset. Runs use equal trial counts and iteration caps. The saved work metrics let readers compare the actual budgets.

The [calibration config](calibration/config.json) and [held-out config](heldout/config.json) are replayable with `python -m kmeans_bench`. The direct paired changes compare capped minus SSE with pool size and optimizer held fixed, and trimmed minus ordinary Lloyd with centers held fixed. The bootstrap resamples the eight held-out dataset-level mean differences.

## Held-out results

### Compact and diffuse outliers

| Method | 5% compact at 10r, 2D, ARI | 5% diffuse at 16r, 2D, ARI |
| --- | ---: | ---: |
| Cap-1 greedy, ordinary Lloyd | 0.720 | 0.854 |
| Cap-1 greedy, trimmed Lloyd | 0.847 | 0.882 |
| 10 candidates, SSE, ordinary Lloyd | 0.719 | 0.788 |
| 10 candidates, capped SSE, ordinary Lloyd | 0.718 | 0.944 |
| 10 candidates, SSE, trimmed Lloyd | 0.809 | 0.783 |
| 10 candidates, capped SSE, trimmed Lloyd | 0.931 | 0.960 |
| 15 candidates, SSE, ordinary Lloyd | 0.719 | 0.757 |
| 15 candidates, capped SSE, ordinary Lloyd | 0.716 | 0.967 |
| 15 candidates, SSE, trimmed Lloyd | 0.785 | 0.749 |
| 15 candidates, capped SSE, trimmed Lloyd | **0.962** | **0.968** |
| True means, ordinary Lloyd | 0.716 | 0.967 |
| True means, trimmed Lloyd | 0.968 | 0.969 |

On the compact case, capping the 15-candidate prune cut the proportion of trials that seeded an outlier from **75.0% to 2.5%**. Ordinary Lloyd then finished with an outlier-only center in every trial of both arms. With trimmed Lloyd, the paired ARI advantage of the capped prune was **0.177 [0.159, 0.192]**. Of the 78 capped-prune starts that missed the compact contaminant, the trimmed fits averaged **0.968** ARI. The two starts that seeded it averaged **0.723**.

On severe diffuse outliers, the 15-candidate capped prune gained **0.210 [0.175, 0.240]** ARI even with ordinary Lloyd. Its mean nearly matched the true-mean diagnostic. Adding trimming then changed ARI by **0.001 [−0.0004, 0.0030]** on the same starts. [Paired results](heldout/pool_deltas.csv)

### Rare-group recovery

| Method | Rare row in pool | Rare row seeded | Mean rare F1 | Mean F1 after trimming | Rare rows retained after trimming |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cap-8 greedy | — | 13.3% | 0.380 | 0.216 | 20.6% |
| 10 candidates, SSE | 25.4% | 18.5% | 0.403 | 0.255 | 23.6% |
| 10 candidates, capped SSE | 25.4% | 3.5% | 0.291 | 0.143 | 13.6% |
| 15 candidates, SSE | 35.8% | 23.8% | **0.419** | **0.278** | 26.2% |
| 15 candidates, capped SSE | 35.8% | 1.5% | 0.284 | 0.117 | 10.3% |

These are equal-weight averages across six rare-group scenarios. Both pruning rules see the same candidates. The larger pool exposed more rare rows, and capped pruning often removed them. In the clean 1% rare case at 6r, the 15-candidate SSE prune reached **0.800** rare F1. Capped pruning gave **0.525** with ordinary Lloyd and **0.051** with trimming. In the 1%-rare case with 10% contamination, both pool sizes and pruning rules gave F1 below **0.024**.

With 15 candidates and capped pruning, the ambiguity flag identified a discarded candidate labeled as an outlier in **72.5%** of runs on the 5% compact case. It also flagged a discarded candidate labeled as rare in **9.2%** of starts averaged over the six rare cases. These figures give the origins of the flagged candidate rows. A protection rule based on these geometric criteria would have to contend with both origins. [Scenario summaries](heldout/summary.csv)

### Selecting one fit from ten starts

For each dataset seed, the same ten converged fits can be ranked by either final full-data SSE or final capped SSE with the shared cutoff. On the 5% compact case, this raised the selected fit's mean ARI from **0.728 to 0.968** for cap-1 greedy with trimming and from **0.906 to 0.968** for the 15-candidate capped prune with trimming. On the 10%-contamination rare case, both selection scores chose fits with **zero** rare F1 from these two methods. [Raw fits](heldout/runs.csv)

### Compute and conclusion

Across the ten cases, the 10-candidate capped prune with trimming averaged **396,000** point-to-center evaluations and **27.1 ms** per start including setup. The 15-candidate version averaged **389,000** and **33.1 ms**. Cap-1 greedy with trimming averaged **451,000** and **24.4 ms**. The larger pool can reduce refinement work on particular scenarios, but its backward-elimination passes still cost time. These timings describe this run.

The capped prune is promising for remote outliers, with trimmed refinement particularly important for the compact case. The tested cutoff and fixed 5% trim incurred substantial rare-recovery losses, so the result supports a targeted method and a separate rare-preservation experiment. All **16,800** fits converged. Verification checked dataset split isolation, pool identity across objectives, matched starting rows across optimizers, and one fixed cutoff per held-out dataset.
