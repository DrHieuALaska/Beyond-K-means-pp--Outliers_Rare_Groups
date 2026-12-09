# Robustness cap sweep

The sweep compares uniform, vanilla k-means++, greedy k-means++, and cap factors **1, 2, 4, and 8** on **51 synthetic scenarios**. Each scenario uses 5,000 inliers from five Gaussian components with unit variance in each coordinate. The seven stochastic methods share the same first seed in each of 10 trials on each of eight dataset seeds. A diagnostic labeled **True means** starts Lloyd at the five generating means once per dataset. All fits use all rows, including injected contaminants.

The [current milestone results](../milestone/README.md#robustness) repeat this grid with capped-greedy initializers at factors 1 and 8.

| Suite | Scenarios | Fits | Files |
| --- | ---: | ---: | --- |
| Remote outliers | 26 | 14,768 | [Raw runs](remote_outliers/runs.csv) · [Summary](remote_outliers/summary.csv) · [Paired deltas](remote_outliers/paired_deltas.csv) · [Config](remote_outliers/config.json) · [Metadata](remote_outliers/metadata.json) |
| Rare clusters | 25 | 14,200 | [Raw runs](rare_clusters/runs.csv) · [Summary](rare_clusters/summary.csv) · [Paired deltas](rare_clusters/paired_deltas.csv) · [Config](rare_clusters/config.json) · [Metadata](rare_clusters/metadata.json) |

## Scenario design

- **Remote outliers.** Clean controls and 1% diffuse contamination at `10r` in 2, 5, 15, and 30 dimensions. The 2D distance series holds diffuse contamination at 5% and varies the target from `3r` to `16r`. Its contamination series holds the target at `10r` and varies the diffuse share from 0.5% to 10%. Additional cases cover single points, compact groups, 5% diffuse contamination in 15D, and 0.5%, 1%, and 5% genuine rare groups exposed to 1% diffuse contamination.
- **Rare clusters.** The 2D series uses rare groups from 0.25% to 10% of inliers, both clean and with a mirrored contaminant of the same covariance and count. At 1% rare prevalence, additional cases vary dimension (2, 15, and 30), rare separation (`2.5r`, `√13r`, and `6r`), contaminant share (0.5%, approximately 1%, 2%, and 10% of all rows), and contaminant distance (`√13r`, `6r`, and `10r`). In the matched separation series, both group means move together. The clean separation series isolates the rare group's location.

Distances use the inlier RMS radius `r = √d`. Output method names for caps 1, 2, 4, and 8 are `capped_pp_1`, `capped_pp_2`, `capped_pp`, and `capped_pp_8`, respectively. The saved paired deltas use vanilla k-means++ as the reference. The tables below give the mean over runs in each scenario to three decimals. [Metric definitions](../../src/kmeans_bench/evaluation/README.md)

## Findings

- **Heavy diffuse contamination in 2D.** At 5% contamination and `16r`, cap 2 reached **0.825** mean inlier ARI, ahead of uniform (**0.766**), greedy (**0.565**), and vanilla (**0.524**). The paired ARI gain over uniform was **0.059** with a 95% bootstrap interval of **[0.039, 0.080]**. At 10% contamination and `10r`, cap 1 led with **0.759**, compared with **0.718** for uniform, **0.640** for greedy, and **0.524** for vanilla. At 5% and `10r`, cap 1 allocated **6.25%** of seeds to outliers, compared with **32.50%** for vanilla.
- **Clean, moderate, and higher-dimensional cases.** Greedy had the highest mean inlier ARI in **19 of 26** remote scenarios. With 1% compact contamination at `10r` in 15D, greedy reached **0.963** and cap 8 led the caps at **0.910**. With 5% compact contamination at `10r` in 2D, every stochastic method and the true-mean diagnostic scored between **0.722 and 0.726**. In that 2D case, replaying the true-mean starts showed that Lloyd devoted one center exclusively to outliers on all eight datasets, leaving four centers for five genuine groups.
- **Rare-group recovery.** Cap 8 led the four caps on mean rare F1 in **16 of 25** cases and led or tied among all seven methods in **8 of 25**. In the 30D matched 1% case, its F1 was **0.588**, ahead of vanilla (**0.550**) and greedy (**0.463**). In clean 2D with a 1% rare group, moving the rare mean from `2.5r` to `6r` raised true-mean-start F1 from **0.138** to **1.000**. Cap 8 rose from **0.079** to **0.688**, with vanilla and greedy both reaching **0.738** at `6r`.
- **ARI can hide a missed rare group.** With a 1% rare group and a 10% contaminant group in 2D, greedy had **0.968** inlier ARI and **0.011** rare F1. The true-mean start reached **0.718** rare F1, and each stochastic method had rare F1 below **0.084**. Report both metrics when comparing seeding on imbalanced data.

Bootstrap intervals resample the eight datasets after averaging trial differences within each dataset. The scenario grid and selected comparisons are exploratory.

### Scenario figures

These figures use the [37,128 milestone fits](../milestone/README.md#robustness), including cap-1 greedy and cap-8 greedy. The scenario tables below record the seven-method cap sweep used to choose the two caps.

![Nine-initializer comparison of mean inlier ARI and rare F1 across selected distance, dimension, prevalence, and contamination sweeps](scenario_trends.png)

| Figure | Comparisons |
| --- | --- |
| [Compact outliers](compact_outlier_trends.png) | Inlier ARI, outlier seed share, and seed coverage as compact contamination share and dimension vary |
| [Single outliers and clean controls](single_outlier_trends.png) | One outlier at 3r or 10r versus clean 2D data, plus clean controls across dimensions |
| [Compact versus diffuse outliers](contamination_shape_comparison.png) | Paired changes in inlier ARI and outlier seed share at matched distances, shares, and dimensions |
| [Rare clusters with contamination](rare_contaminant_trends.png) | Rare F1 and rare-group seeding as contaminant distance, rare prevalence, or dimension varies |

The [robustness report](../../output/pdf/robustness_report.pdf) includes these figures and the nine-method milestone tables.

## Remote outliers by scenario

Mean **inlier ARI** measures how well the fit recovers the generating labels of the inlier rows.

| Scenario | Uniform | Vanilla | Greedy | Cap 1 | Cap 2 | Cap 4 | Cap 8 | True means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_2d` | 0.899 | 0.930 | 0.963 | 0.927 | 0.930 | 0.931 | 0.951 | 0.971 |
| `single_3r_2d` | 0.914 | 0.951 | 0.963 | 0.923 | 0.919 | 0.951 | 0.955 | 0.971 |
| `single_10r_2d` | 0.910 | 0.959 | 0.963 | 0.923 | 0.931 | 0.947 | 0.955 | 0.971 |
| `diffuse_1pct_3r_2d` | 0.906 | 0.955 | 0.958 | 0.947 | 0.935 | 0.935 | 0.955 | 0.970 |
| `diffuse_1pct_10r_2d` | 0.893 | 0.843 | 0.927 | 0.927 | 0.902 | 0.917 | 0.895 | 0.971 |
| `diffuse_5pct_3r_2d` | 0.915 | 0.955 | 0.971 | 0.948 | 0.931 | 0.939 | 0.938 | 0.971 |
| `diffuse_5pct_10r_2d` | 0.807 | 0.625 | 0.763 | 0.840 | 0.832 | 0.813 | 0.743 | 0.971 |
| `compact_1pct_10r_2d` | 0.898 | 0.843 | 0.877 | 0.913 | 0.897 | 0.916 | 0.902 | 0.967 |
| `clean_15d` | 0.803 | 0.920 | 0.989 | 0.874 | 0.882 | 0.906 | 0.920 | 1.000 |
| `diffuse_1pct_10r_15d` | 0.823 | 0.854 | 0.973 | 0.885 | 0.899 | 0.880 | 0.890 | 1.000 |
| `compact_1pct_10r_15d` | 0.809 | 0.861 | 0.963 | 0.887 | 0.888 | 0.881 | 0.910 | 1.000 |
| `diffuse_5pct_6r_2d` | 0.870 | 0.865 | 0.906 | 0.899 | 0.889 | 0.869 | 0.847 | 0.971 |
| `diffuse_5pct_16r_2d` | 0.766 | 0.524 | 0.565 | 0.805 | 0.825 | 0.788 | 0.718 | 0.968 |
| `diffuse_0p5pct_10r_2d` | 0.910 | 0.882 | 0.957 | 0.942 | 0.938 | 0.931 | 0.919 | 0.971 |
| `diffuse_2p5pct_10r_2d` | 0.830 | 0.724 | 0.849 | 0.868 | 0.879 | 0.869 | 0.839 | 0.970 |
| `diffuse_10pct_10r_2d` | 0.718 | 0.524 | 0.640 | 0.759 | 0.741 | 0.679 | 0.597 | 0.969 |
| `clean_5d` | 0.918 | 0.985 | 0.989 | 0.975 | 0.964 | 0.957 | 0.975 | 1.000 |
| `diffuse_1pct_10r_5d` | 0.887 | 0.871 | 0.972 | 0.946 | 0.930 | 0.924 | 0.919 | 1.000 |
| `clean_30d` | 0.802 | 0.932 | 0.989 | 0.867 | 0.893 | 0.904 | 0.932 | 1.000 |
| `diffuse_1pct_10r_30d` | 0.829 | 0.856 | 0.970 | 0.872 | 0.889 | 0.908 | 0.892 | 1.000 |
| `diffuse_5pct_3r_15d` | 0.861 | 0.929 | 0.992 | 0.913 | 0.916 | 0.932 | 0.929 | 1.000 |
| `diffuse_5pct_10r_15d` | 0.837 | 0.703 | 0.888 | 0.870 | 0.871 | 0.847 | 0.774 | 1.000 |
| `compact_5pct_10r_2d` | 0.725 | 0.722 | 0.723 | 0.725 | 0.723 | 0.723 | 0.723 | 0.726 |
| `diffuse_1pct_10r_rare_0p5pct_2d` | 0.937 | 0.935 | 0.948 | 0.940 | 0.946 | 0.943 | 0.939 | 0.982 |
| `diffuse_1pct_10r_rare_1pct_2d` | 0.951 | 0.935 | 0.958 | 0.954 | 0.948 | 0.951 | 0.950 | 0.984 |
| `diffuse_1pct_10r_rare_5pct_2d` | 0.933 | 0.912 | 0.961 | 0.928 | 0.933 | 0.938 | 0.932 | 0.985 |

### Rare-group F1 with diffuse outliers

| Scenario | Uniform | Vanilla | Greedy | Cap 1 | Cap 2 | Cap 4 | Cap 8 | True means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diffuse_1pct_10r_rare_0p5pct_2d` | 0.024 | 0.019 | 0.012 | 0.024 | 0.023 | 0.014 | 0.024 | 0.086 |
| `diffuse_1pct_10r_rare_1pct_2d` | 0.287 | 0.205 | 0.176 | 0.336 | 0.291 | 0.326 | 0.306 | 0.778 |
| `diffuse_1pct_10r_rare_5pct_2d` | 0.586 | 0.379 | 0.684 | 0.501 | 0.550 | 0.574 | 0.562 | 0.977 |

## Rare clusters by scenario

Mean **rare-cluster F1** scores recovery of the genuine rare component among the inlier rows.

| Scenario | Uniform | Vanilla | Greedy | Cap 1 | Cap 2 | Cap 4 | Cap 8 | True means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rare_0p5pct_clean` | 0.036 | 0.040 | 0.042 | 0.033 | 0.041 | 0.040 | 0.037 | 0.100 |
| `rare_0p5pct_matched` | 0.036 | 0.040 | 0.036 | 0.032 | 0.036 | 0.032 | 0.035 | 0.099 |
| `rare_1pct_clean` | 0.160 | 0.177 | 0.135 | 0.168 | 0.166 | 0.183 | 0.181 | 0.732 |
| `rare_1pct_matched` | 0.142 | 0.129 | 0.132 | 0.125 | 0.110 | 0.110 | 0.136 | 0.732 |
| `rare_5pct_clean` | 0.644 | 0.728 | 0.813 | 0.643 | 0.582 | 0.740 | 0.752 | 0.971 |
| `rare_5pct_matched` | 0.522 | 0.581 | 0.437 | 0.570 | 0.522 | 0.570 | 0.594 | 0.971 |
| `rare_0p25pct_clean` | 0.013 | 0.011 | 0.012 | 0.012 | 0.012 | 0.014 | 0.012 | 0.033 |
| `rare_0p25pct_matched` | 0.014 | 0.014 | 0.011 | 0.010 | 0.010 | 0.012 | 0.015 | 0.033 |
| `rare_2pct_clean` | 0.541 | 0.619 | 0.608 | 0.461 | 0.550 | 0.573 | 0.631 | 0.922 |
| `rare_2pct_matched` | 0.438 | 0.550 | 0.427 | 0.480 | 0.469 | 0.538 | 0.538 | 0.922 |
| `rare_10pct_clean` | 0.861 | 0.860 | 0.984 | 0.873 | 0.861 | 0.873 | 0.860 | 0.984 |
| `rare_10pct_matched` | 0.529 | 0.504 | 0.442 | 0.517 | 0.528 | 0.479 | 0.528 | 0.984 |
| `rare_1pct_clean_15d` | 0.549 | 0.588 | 0.650 | 0.525 | 0.500 | 0.537 | 0.588 | 1.000 |
| `rare_1pct_matched_15d` | 0.474 | 0.525 | 0.525 | 0.487 | 0.425 | 0.524 | 0.537 | 1.000 |
| `rare_1pct_clean_30d` | 0.463 | 0.562 | 0.613 | 0.525 | 0.487 | 0.562 | 0.575 | 1.000 |
| `rare_1pct_matched_30d` | 0.463 | 0.550 | 0.463 | 0.475 | 0.463 | 0.487 | 0.588 | 1.000 |
| `rare_1pct_2p5r_clean` | 0.069 | 0.075 | 0.078 | 0.066 | 0.060 | 0.066 | 0.079 | 0.138 |
| `rare_1pct_2p5r_matched` | 0.064 | 0.059 | 0.061 | 0.059 | 0.061 | 0.067 | 0.062 | 0.138 |
| `rare_1pct_6r_clean` | 0.600 | 0.738 | 0.738 | 0.500 | 0.562 | 0.588 | 0.688 | 1.000 |
| `rare_1pct_6r_matched` | 0.550 | 0.550 | 0.613 | 0.450 | 0.425 | 0.524 | 0.575 | 1.000 |
| `rare_1pct_contaminant_0p5pct` | 0.131 | 0.176 | 0.131 | 0.142 | 0.145 | 0.131 | 0.166 | 0.732 |
| `rare_1pct_contaminant_2pct` | 0.157 | 0.151 | 0.121 | 0.146 | 0.156 | 0.138 | 0.162 | 0.732 |
| `rare_1pct_contaminant_10pct` | 0.066 | 0.084 | 0.011 | 0.057 | 0.068 | 0.078 | 0.078 | 0.718 |
| `rare_1pct_contaminant_6r` | 0.135 | 0.139 | 0.123 | 0.126 | 0.111 | 0.130 | 0.120 | 0.732 |
| `rare_1pct_contaminant_10r` | 0.123 | 0.087 | 0.041 | 0.131 | 0.116 | 0.126 | 0.151 | 0.732 |

## Verification

All 28,968 fits converged. The saved fits use the expected dataset and trial seeds, and paired stochastic runs share their first selected row. When this sweep was recorded, all 136 datasets used in the original 17 milestone scenarios matched their saved hashes. The 5,576 fits from those scenarios matched the sweep on every recorded field apart from timing.
