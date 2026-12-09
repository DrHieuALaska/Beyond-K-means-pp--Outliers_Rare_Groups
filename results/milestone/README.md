# First milestone results

The paper reproduction and Spam feature comparison account for **600 fits**. The expanded robustness milestone covers **51 scenarios and 37,128 fits**. Every fit has a row in the corresponding `runs.csv`. The saved configs, dataset hashes, and source hashes allow the fits to be replayed.

| Experiment | Fits | Raw runs | Comparison |
| --- | ---: | --- | --- |
| Cloud | 120 | [runs.csv](cloud/runs.csv) | [Paper comparison](cloud/paper_comparison.csv) |
| Norm25 | 120 | [runs.csv](norm25/runs.csv) | [Paper comparison](norm25/paper_comparison.csv) |
| Spam, archived 58 columns | 120 | [runs.csv](spam/runs.csv) | [Paper comparison](spam/paper_comparison.csv) |
| Spam, 57 features | 120 | [runs.csv](spam_features/runs.csv) | [Summary](spam_features/summary.csv) |
| Intrusion | 120 | [runs.csv](intrusion/runs.csv) | [Paper comparison](intrusion/paper_comparison.csv) |
| Remote outliers, 26 scenarios | 18,928 | [runs.csv](remote_outliers/runs.csv) | [Summary](remote_outliers/summary.csv) · [Paired results](remote_outliers/paired_deltas.csv) |
| Rare clusters, 25 scenarios | 18,200 | [runs.csv](rare_clusters/runs.csv) | [Summary](rare_clusters/summary.csv) · [Paired results](rare_clusters/paired_deltas.csv) |

## Paper reproduction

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

Each of the 51 scenarios uses eight dataset seeds and 10 paired starts per stochastic method. The seven methods from the standalone cap sweep run alongside two capped-greedy methods, with one additional Lloyd fit per dataset from the true means. Both hybrids draw three candidates with capped weights and score them using full-data SSE. All methods use ordinary Lloyd updates. [Remote-outlier config](remote_outliers/config.json) · [Rare-cluster config](rare_clusters/config.json)

The report includes the nine-method scenario tables, failure analysis, and five companion figures. [Robustness report](../../output/pdf/robustness_report.pdf) · [Scenario figures](../robustness_cap_sweep/README.md#scenario-figures)

**Cap selection.** Cap 1 had the highest equal-scenario mean inlier ARI of the four caps on the remote suite (0.8944). Cap 8 had the highest equal-scenario mean rare F1 (0.3474) and led the four caps in 16 of 25 rare cases. This selects one setting for each recovery objective from the same exploratory grid. [Standalone cap sweep](../robustness_cap_sweep/README.md)

### Remote outliers

**Capped-greedy results.** Among the nine stochastic methods, cap-8 greedy had the highest equal-scenario mean inlier ARI (**0.9341**) and led or tied in **12 of 26** scenarios. Cap-1 greedy averaged **0.9304** and led in **7** scenarios. Ordinary greedy averaged **0.9083**. Cap-8 greedy beat ordinary greedy in 17 scenarios, tied in two, and trailed in seven.

| Scenario | Greedy | Cap 1 | Cap 8 | Cap-1 greedy | Cap-8 greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, 30D | 0.989 | 0.867 | 0.932 | 0.933 | 0.989 |
| 5% diffuse at 10r, 2D | 0.763 | 0.840 | 0.743 | 0.902 | 0.877 |
| 5% diffuse at 16r, 2D | 0.565 | 0.805 | 0.718 | 0.843 | 0.747 |
| 10% diffuse at 10r, 2D | 0.640 | 0.759 | 0.597 | 0.806 | 0.730 |
| 1% compact at 10r, 15D | 0.963 | 0.887 | 0.910 | 0.940 | 0.970 |
| 5% compact at 10r, 2D | 0.723 | 0.725 | 0.723 | 0.724 | 0.723 |

At 5% diffuse contamination and 10r in 2D, cap-1 greedy improved inlier ARI by **0.063 [0.034, 0.092]** over cap 1 alone and by **0.140 [0.111, 0.179]** over greedy. Its outlier seed share was **3.25%**, versus **6.25%** for cap 1 and **18.00%** for greedy. At 5% compact contamination and 10r in 2D, both hybrids still ended near **0.724** ARI. True-mean starts averaged **0.726**, consistent with a failure during ordinary Lloyd refinement on this compact case. [Raw fits](remote_outliers/runs.csv) · [All scenario means](remote_outliers/summary.csv)

On the three remote scenarios with a rare group, the best hybrid rare F1 was **0.032**, **0.429**, and **0.745** at 0.5%, 1%, and 5% genuine prevalence, respectively. Ordinary greedy scored **0.012**, **0.176**, and **0.684**. The smallest group remained difficult for every method. [Mixed-case results](remote_outliers/summary.csv)

**Cap-4 reference.**

With **5% diffuse contamination at 10 RMS radii in 2D**, capping reduced the share of selected seeds that were outliers from **32.50% to 11.75%**. Inlier ARI rose from **0.6245 to 0.8132**, a paired difference of **+0.1887** with a 95% dataset-bootstrap interval of **[+0.1622, +0.2181]**. At the same contamination fraction and a distance of 3 RMS radii, the ARI difference was **−0.0163 [−0.0323, +0.0069]**. The largest gain occurred with distant contamination in this grid.

In the 15D compact-contamination case at 1% and 10 RMS radii, capping reduced outlier seeds from **7.25% to 2.50%** and reduced inlier SSE per point from **26.78 to 24.36**. Full-data SSE per point increased from **33.85 to 35.29**, illustrating how the two objectives can favor different fits. The outlier seed rate was zero for both vanilla and capped k-means++ in the tested single-outlier cases. [Scenario summaries](remote_outliers/summary.csv)

### Genuine rare clusters

**Capped-greedy results.** Cap-1 greedy averaged **0.3277** rare F1 across 25 scenarios, up from **0.3045** for cap 1. Cap-8 greedy averaged **0.3321**, compared with **0.3298** for ordinary greedy and **0.3474** for cap 8 alone, the highest of the nine stochastic methods. Cap-8 greedy seeded the genuine rare group in **13.55%** of trials, compared with **16.20%** for cap 8 alone.

| Scenario | Greedy | Cap 1 | Cap 8 | Cap-1 greedy | Cap-8 greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean 0.5% rare group, 2D | 0.042 | 0.033 | 0.037 | 0.037 | 0.042 |
| Clean 1% rare group at 6r, 2D | 0.738 | 0.500 | 0.688 | 0.588 | 0.688 |
| 5% rare group with mirrored contaminant, 2D | 0.437 | 0.570 | 0.594 | 0.486 | 0.473 |
| 1% rare group with mirrored contaminant, 30D | 0.463 | 0.475 | 0.588 | 0.538 | 0.600 |
| 1% rare group with 10% contamination, 2D | 0.011 | 0.057 | 0.078 | 0.022 | 0.004 |

For the mirrored 1% group in 30D, cap-8 greedy's paired gain over greedy was **0.138 [0.088, 0.200]**. Its gain over cap 8 alone was **0.013 [−0.125, 0.150]**. In the 2D mirrored 5% case, the difference against cap 8 alone was **−0.121 [−0.206, −0.011]**. [Raw fits](rare_clusters/runs.csv) · [All scenario means](rare_clusters/summary.csv)

**Cap-4 reference.**

In the matched **0.5%** case, capped seeding reduced rare-cluster F1 from **0.0398 to 0.0321**. Both methods had inlier ARI near **0.897**, so the aggregate score obscured the failure to recover the rare group. Starting Lloyd at the true means yielded rare-cluster F1 of **0.0995** even in the clean 0.5% case, showing that the Lloyd updates contributed to the loss. In the matched **5%** case, base and capped k-means++ had F1 of **0.5815** and **0.5697**, while starting Lloyd at the true means reached **0.9709**. At that size, good initialization can make a substantial difference. [Scenario summaries](rare_clusters/summary.csv)

The paired intervals resample the eight dataset-level mean differences. The hybrid evaluation reuses the grid and seeds that informed cap selection. All 37,128 runs converged. The 28,968 original cap-sweep fits match their saved recovery metrics, selected seed rows, and iteration counts.
