# Recorded benchmark results

The paper reproduction and Spam feature comparison account for **600 fits**. The expanded robustness milestone covers **60 scenarios and 62,880 fits**. Every fit has a row in the corresponding `runs.csv`. The saved configs, dataset hashes, and source hashes allow the fits to be replayed.

| Experiment | Fits | Raw runs | Comparison |
| --- | ---: | --- | --- |
| Cloud | 120 | [runs.csv](cloud/runs.csv) | [Paper comparison](cloud/paper_comparison.csv) |
| Norm25 | 120 | [runs.csv](norm25/runs.csv) | [Paper comparison](norm25/paper_comparison.csv) |
| Spam, archived 58 columns | 120 | [runs.csv](spam/runs.csv) | [Paper comparison](spam/paper_comparison.csv) |
| Spam, 57 features | 120 | [runs.csv](spam_features/runs.csv) | [Summary](spam_features/summary.csv) |
| Intrusion | 120 | [runs.csv](intrusion/runs.csv) | [Paper comparison](intrusion/paper_comparison.csv) |
| Remote outliers, 31 scenarios | 32,488 | [runs.csv](remote_outliers/runs.csv) | [Summary](remote_outliers/summary.csv) · [Paired results](remote_outliers/paired_deltas.csv) |
| Rare clusters, 29 scenarios | 30,392 | [runs.csv](rare_clusters/runs.csv) | [Summary](rare_clusters/summary.csv) · [Paired results](rare_clusters/paired_deltas.csv) |

## Paper reproduction

[Reproduction report (PDF)](../../output/pdf/kmeans_pp_reproduction_report.pdf) compares mean SSE, best-of-20 SSE, and runtime across Cloud, Norm25, Intrusion, and Spam.

Cloud and Norm25 form the core reproduction. Each method gets 20 runs per dataset and value of `k`, matching Tables 1 and 2. Cloud uses the unscaled first block of the UCI source and matches the authors' archived matrix entry for entry. Norm25 uses the archived 25-center generator with 400 points per center and the documented default Microsoft C runtime seed of 1. The authors distributed the generator in a C++ test ZIP. The code calls `rand()` without an explicit `srand()` call. The Python experiments use `run_seed = 2007` to derive separate trial seeds and pair the first center between methods. [Paper, Section 6 and reference 3](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) · [Authors' test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip) · [Microsoft C runtime](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/srand?view=msvc-170)

Each SSE column shows the archived mean per point, the Python mean per point, and the relative change, calculated as `100 × (Python / archive − 1)`. The final column compares each study's reduction from uniform to k-means++ as a percentage-point gap. Using the archived trial summaries for absolute means preserves more precision than reconstructing them from the paper's rounded improvements.

| Dataset | `k` | Uniform mean, archive → Python (relative change) | K-means++ mean, archive → Python (relative change) | SSE reduction, paper → Python (gap) |
| --- | ---: | ---: | ---: | ---: |
| Cloud | 10 | 7,920.89 → 7,351.95 (−7.18%) | 6,152.33 → 6,065.44 (−1.41%) | 22.33% → 17.50% (−4.83 pp) |
| Cloud | 25 | 3,636.80 → 3,647.78 (+0.30%) | 2,081.53 → 2,083.66 (+0.10%) | 42.76% → 42.88% (+0.12 pp) |
| Cloud | 50 | 1,866.88 → 2,028.94 (+8.68%) | 1,138.61 → 1,151.55 (+1.14%) | 39.01% → 43.24% (+4.23 pp) |
| Norm25 | 10 | 136,542.00 → 136,423.93 (−0.09%) | 124,975.00 → 124,261.49 (−0.57%) | 8.47% → 8.92% (+0.45 pp) |
| Norm25 | 25 | 42,331.60 → 45,525.86 (+7.55%) | 15.525 → 293.779 (+1,792.30%) | 99.96% → 99.35% (−0.61 pp) |
| Norm25 | 50 | 7,749.97 → 4,604.63 (−40.59%) | 14.7126 → 14.7354 (+0.16%) | 99.81% → 99.68% (−0.13 pp) |

### Why the results differ

- **Controlled replay.** We compiled the archived C++ with MSYS2 GCC 15.2.0 in C++14 mode. A small driver selected one dataset and `k` per process and logged the initial centers at full double precision. The C++ replay matched all **240 final SSE values per point** in the archived logs to their printed precision. We then gave the same starting centers to our Python Lloyd optimizer and again matched **240 of 240** values. This isolates the historical versus modern starting centers as the explanation for the observed final-SSE differences on these settings. The archive's shared C random stream and the Python runner's paired NumPy streams produce different starts.
- **Cloud at `k = 50`.** The relative improvement changes by **+4.23 percentage points**. Most of that change comes from uniform seeding ending **8.68% higher** than the archived uniform baseline. K-means++ ends **1.14% higher** than its own archived mean.
- **Norm25 at `k = 25`.** K-means++ recovers the generating partition in **19 of 20** trials. The other trial starts with seeds in only **24 of 25** generating groups and ends at **5,580.60 SSE per point** despite having 25 occupied clusters. The other 19 give **15.525 SSE per point**, which is also the median to archived precision. The one failed start drives the mean to **293.779**. This is why the absolute method gap is large even though both studies report roughly a 99% reduction over uniform.
- **Timing.** The Python Lloyd routine retains an empty center, while the historical routine removes it. The controlled replay shows that both routines reached the same final SSE at the logs' precision for the tested historical starts. Timing is sensitive to the implementation and machine. On Cloud at `k = 25`, k-means++ reduced mean runtime by **24.24%** in Python and **43.21%** in the paper. The Python runs reduced mean Lloyd iterations from **39.35 to 18.95**. The [Cloud](cloud/paper_comparison.csv) and [Norm25](norm25/paper_comparison.csv) tables record minimum SSE and mean total time.

### Sensitivity to more starts

For a supplementary check, we extended the same `run_seed = 2007` trial sequence from 20 to 100 on two settings. The means of the first 20 trials matched the saved results.

| Setting | 20 starts per method | 100 starts per method |
| --- | ---: | ---: |
| Cloud, `k = 50`, SSE reduction over uniform | 43.24% | 41.74% |
| Norm25, `k = 25`, mean k-means++ SSE per point | 293.779 | 112.959 |
| Norm25, `k = 25`, exact k-means++ recoveries | 19 of 20 | 98 of 100 |

The extra starts help estimate variability under the Python protocol. Keep the 20-trial comparison alongside the paper because the mean and best-of-20 statistic answer a different question from a 100-trial summary.

## Spam follow-up

The unscaled UCI file matches the authors' archived matrix entry for entry and in the original row order. The historical run includes all 58 columns, including the binary spam target. The feature-only run removes the target and reuses the same trial seeds. Each method has 20 runs at each value of `k`, and all 240 runs converged. [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase) · [Authors' test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip)

| `k` | Uniform mean SSE / point, archive → Python | K-means++ mean SSE / point, archive → Python | Paper reduction | Python reduction, 58 cols (gap) | Python reduction, 57 features |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 36,981.90 → 36,916.57 | 18,703.00 → 18,954.07 | 49.43% | 48.66% (−0.77 pp) | 48.66% |
| 25 | 32,877.40 → 32,809.08 | 3,696.23 → 3,833.59 | 88.76% | 88.32% (−0.44 pp) | 88.39% |
| 50 | 31,829.60 → 32,199.14 | 1,480.04 → 1,472.91 | 95.35% | 95.43% (+0.08 pp) | 95.40% |

The 58-column mean reductions were within **0.78 percentage points** of the paper for all three values of `k`. Omitting the label changed the reductions by less than **0.08 percentage points** in these raw-feature runs. The k-means++ mean was within **3.72%** of the archived mean in every case. [Paper, Table 4](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) · [Recorded comparison](spam/paper_comparison.csv)

The largest minimum-SSE gap came from uniform seeding at `k = 50`. Its archived best was **23,842.70** per point, and the best modern start reached **30,375.49** (+27.40%). The archived best was its first uniform Lloyd trial. We reconstructed that start with the Windows C runtime sequence after the 200 earlier uniform seeding-only starts. Python Lloyd reached **23,842.71294** per point, matching the archived value to its printed precision. This confirms that our optimizer can reach the historical best when given that start.

## Intrusion follow-up

We used the **494,019 × 35** `intrusion_input.txt` from the authors' test archive in its original row order and scale. Each method had **20 trials per value of `k`** with the same NumPy trial-seed protocol as the other reproductions. All **120 fits** converged with the requested number of occupied clusters. The longest fit took 489 Lloyd iterations, so the Intrusion config allows up to 1,000. [Authors' test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip)

| `k` | Uniform mean SSE / point, archive → Python | K-means++ mean SSE / point, archive → Python | Paper reduction | Python reduction (gap) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 338,665,000 → 323,973,701 (−4.34%) | 22,468,200 → 24,218,513 (+7.79%) | 93.37% | 92.52% (−0.85 pp) |
| 25 | 314,932,000 → 308,308,749 (−2.10%) | 2,503,820 → 2,517,909 (+0.56%) | 99.20% | 99.18% (−0.02 pp) |
| 50 | 307,878,000 → 307,503,757 (−0.12%) | 493,718 → 500,579 (+1.39%) | 99.84% | 99.84% (−0.003 pp) |

At `k = 10` the lower uniform baseline and higher k-means++ mean both reduce the gain relative to Table 3. At `k = 25` and `k = 50` the group-level reductions are very close. The [paper comparison](intrusion/paper_comparison.csv) also reports the minimum SSE and mean total time for each setting. [Paper, Table 3](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)

Initialization samples from the full matrix. Lloyd computes weighted updates on **141,477 distinct rows**, retaining every original occurrence in the update and SSE. Distance bounds skip assignments when they certify that the previous label stays valid. The run used an Intel Core 7 150U on Windows with four Numba threads for those assignment kernels. Compilation and compression were outside the measured fit times. The different optimization kernel and hardware affect time comparisons with the paper. [Intrusion run metadata](intrusion/metadata.json)

For a backend check, we replayed the saved seeds for uniform trial 16 and k-means++ trial 2 at `k = 10` through ordinary Lloyd on all rows. The two backends matched assignments exactly and SSE to floating-point precision.

## Robustness

All 60 scenarios use eight dataset seeds and ten paired starts per stochastic method. Ordinary Lloyd uses all observations. The 13 stochastic methods include the nine original direct seeders, two mixed-pool controls, and two enriched-pool methods. Each dataset receives one additional true-mean start. The enriched variants use the scenario's known rare-group count as their replacement budget. Both pool objectives share the same candidates for a given budget. [Rare-cluster config](rare_clusters/config.json) ? [Remote-outlier config](remote_outliers/config.json)

The nine new cases test zero, one, and two rare groups, including an unequal pair, a nearby 5D Student-t pair, diffuse contamination, and a compact contaminant smaller than either genuine rare group. The 51 legacy scenarios keep their original definitions and dataset seeds. Equal-mass mirrored and strong compact cases remain stress cases for interpretation. The prior [cap sweep](../robustness_cap_sweep/README.md) motivated the default capped-greedy references. The [updated robustness report](../../output/pdf/robustness_report.pdf) contains tables for all 60 scenarios.

### Milestone figures

- [Scenario trends](figures/scenario_trends.png) compares matched changes in outlier distance, contamination share, dimension, and rare-group geometry.
- [All-scenario overview](figures/scenario_overview.png) shows the full method grid on inlier ARI for remote outliers and weaker-group F1 for rare clusters.
- [Multi-rare recovery](figures/multi_rare_recovery.png) follows both genuine rare groups from candidate coverage through seed retention and final F1.
- [Quality and runtime](figures/quality_runtime.png) compares measured amortized cost and recovery in three representative cases.

### Reading the new results

For multi-rare cases, use `rare_f1_min` to check the weaker group, alongside `rare_f1_by_group` and `rare_f1`. The pool diagnostics show how often all genuine rare groups entered the pool and how often all were retained as starting seeds. Correct comparisons between pool arms should use `time_ns_amortized` when prefit setup is needed.

The table shows selected case means. The capped-greedy column takes the better mean of caps 1 and 8 for the listed metric. For rare-group cases the metric is the mean of each trial's lowest genuine rare-group F1. For the first two cases the metric is inlier ARI.

| Case | Best capped-greedy | Mixed SSE | Enriched SSE | Enriched cap | True-mean Lloyd |
| --- | ---: | ---: | ---: | ---: | ---: |
| No rare groups + broad diffuse 5% | 0.844 | 0.774 | 0.774 | 0.969 | 0.969 |
| Diffuse 5%, 16 radii | 0.843 | 0.760 | 0.760 | 0.968 | 0.968 |
| One rare 1%, clean | 0.426 | 0.599 | 0.874 | 0.250 | 0.999 |
| One rare 1% + diffuse 2% | 0.477 | 0.537 | 0.913 | 0.356 | 0.974 |
| Two equal rare groups, clean | 0.686 | 0.685 | 0.922 | 0.698 | 0.996 |
| Two equal rare groups + diffuse 2% | 0.514 | 0.566 | 0.784 | 0.552 | 0.960 |
| Two nearby rare groups, 5D | 0.050 | 0.037 | 0.437 | 0.025 | 0.999 |
| Two unequal rare groups, clean | 0.065 | 0.053 | 0.064 | 0.047 | 0.998 |
| Two unequal rare groups + compact 0.25% | 0.307 | 0.410 | 0.168 | 0.371 | 0.994 |

**Keep capped-greedy as the default.** The focused alternatives below reflect the regimes tested here.

- **Comparable rare groups.** Enriched SSE is useful in the clean and moderate-diffuse cases. For equal rare groups plus diffuse contamination, coverage of both groups rose from 3/80 to 79/80 and SSE retained both seeds in 62/80 trials.
- **Unequal rare groups.** For the clean 100-vs-25-row case, both rare groups appeared in all 80 enriched pools. SSE kept seeds for both in 3/80 trials, and the smaller group's F1 averaged 0.064. The main loss came after candidate generation.
- **Coherent contaminants.** With a 13-row compact contaminant, the first replacement selected a contaminant in 75/80 trials. This case stayed difficult under the known-count policy. The true-mean fit shows how much recovery remained available from a favorable start.
- **Diffuse contamination without rare groups.** The known-count policy uses zero replacements. The constant-cap mixed and enriched branches therefore have identical candidate and seed choices and reached about 0.969 ARI in the broad 5% case.

All 62,880 fits converged. Verification matched all 408 legacy dataset fingerprints and reproduced starting centers and reported objectives for the 37,128 previous robustness fits. The research branch `P4_seeding` retains the replacement-count, protection, selector, and transfer ablations. The current results are the unified comparison across both configs.
