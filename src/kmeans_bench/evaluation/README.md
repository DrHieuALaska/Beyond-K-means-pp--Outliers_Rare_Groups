# Benchmarks and evaluation metrics

The benchmark measures how seeding affects initial K-means error, final clustering quality, and the work Lloyd's algorithm takes to converge. [`benchmark.py`](benchmark.py) runs the fits, [`metrics.py`](metrics.py) scores them, and [`results.py`](results.py) builds the summaries and comparisons. The [milestone report](../../../results/milestone/README.md) gives the recorded results.

## Benchmarks

### Paper reproduction and Spam sensitivity

Each config runs uniform seeding and original k-means++ at **`k = 10, 25, 50`**, with **20 trials per method and `k`**. That gives 120 fits per config. The four paper configs compare mean final SSE per point, best-of-20 final SSE per point, and mean total runtime with the corresponding paper table. [Paper reference values](../../../configs/reproduction/paper_tables.json)

| Config | Input | What it evaluates |
| --- | --- | --- |
| [Norm25](../../../configs/reproduction/norm25.json) | 10,000 points in 15 dimensions from 25 reconstructed Gaussian components | Table 1 on a well-separated mixture. Its generating labels and means also let us measure seed coverage and, at `k = 25`, cluster recovery. |
| [Cloud](../../../configs/reproduction/cloud.json) | First 1,024-row, 10-feature block of the UCI Cloud file, in the original scale | Table 2 on real-valued data. Lloyd's objective and runtime provide the comparison. |
| [Intrusion](../../../configs/reproduction/intrusion.json) | Authors' archived 494,019 × 35 matrix, in its original order and scale | Table 3 at the largest input size. Seeding uses all rows, and compressed Lloyd weights each distinct row by its original frequency. |
| [Spam](../../../configs/reproduction/spam.json) | Archived 4,601 × 58 representation, including the binary spam target as the last input column | Table 4 on the historical input. |
| [Spam features only](../../../configs/reproduction/spam_features.json) | Same 4,601 rows and trial seeds, with only the 57 email features | Sensitivity to removing the target column. Compare each method's SSE on the same input representation. |

### Robustness

These benchmarks fit **five centers** to data with **5,000 inliers** from five spherical Gaussian components. Each scenario uses **eight dataset seeds**. On each generated dataset, the runner performs **10 trials for each of nine stochastic methods** and one `oracle` fit. That gives **728 fits per scenario**. Injected contaminants participate in fitting, and their labels allow evaluation on the inliers alone. [Full milestone results](../../../results/milestone/README.md)

| Config | Scenarios | Main question |
| --- | --- | --- |
| [Remote outliers](../../../configs/robustness/remote_outliers.json) | 2, 5, 15, and 30 dimensions, with clean controls, single outliers, and diffuse or compact contamination. Contaminated cases include target distances from 3 to 16 RMS radii and diffuse fractions from 0.5% to 10%. Three cases combine diffuse outliers and a genuine rare group. **26 scenarios, 18,928 fits.** | How often do methods seed outliers, and how well do they recover the inlier groups afterward? |
| [Rare clusters](../../../configs/robustness/rare_clusters.json) | Rare fractions from 0.25% to 10%, with targeted variations of dimension, separation, contaminant distance, and contaminant share in 2, 15, and 30 dimensions. **25 scenarios, 18,200 fits.** | Does the initializer give a legitimate small cluster a center, and does that cluster survive Lloyd's updates? |

The inlier RMS radius is `r = √d` for these unit-variance Gaussians. Remote distances are measured to the nearest generating mean. The contamination fraction is the number of injected points divided by the total number of rows after injection. The generator records the realized fraction and distances in `metadata.json`. [Synthetic data generator](../datasets/synthetic.py)

## Methods and trial protocol

| Method | How it chooses the initial centers |
| --- | --- |
| `uniform` | Samples distinct row indices uniformly without replacement. |
| `kmeans_pp` | Starts from a uniform row. Each later center is sampled with probability proportional to its squared distance to the nearest selected center. |
| `greedy_pp` | Draws several k-means++ candidates per step and keeps the one that gives the lowest initial SSE with the centers selected so far. The default is `2 + floor(ln(k))` candidates. |
| `capped_pp_1`, `capped_pp_2`, `capped_pp`, `capped_pp_8` | Cap the squared-distance sampling weight at `cap_factor × median(positive squared distances)` with factors 1, 2, 4, and 8, respectively. |
| `capped_greedy_pp_1`, `capped_greedy_pp_8` | Draw multiple candidates with the capped weights and keep the candidate that gives the lowest full-data SSE. The default candidate count is the same as for `greedy_pp`. |
| `oracle` | Runs Lloyd once from the true inlier means, with all rows included in the fit. This diagnostic shows what happens when the fit starts at known good centers. |

`data_seeds` generate distinct synthetic datasets. The configured `run_seed`, requested `k`, zero-based trial index, and dataset seed determine the derived seed stored in each raw row. Within a trial, the nine stochastic methods in these configs receive the same derived seed and choose the same first row. The runner shuffles method order using a separate derived random stream.

Methods in the same experiment share Lloyd's update rule. The fit stops when assignments stabilize or the run reaches the configured iteration limit. An empty cluster keeps its previous center. Intrusion uses [compressed Lloyd](../optimization/compressed_lloyd.py) to skip redundant work while preserving row weights. [Ordinary Lloyd](../optimization/lloyd.py)

## Per-run metrics

### Objective and convergence

For a point $x_i$ and center set $C$, let $d_i^2(C)$ be the squared Euclidean distance to its nearest center. Then $\mathrm{SSE}(C)=\sum_i d_i^2(C)$. All observations contribute to the full objective, including duplicates and injected outliers.

| Field | What it measures |
| --- | --- |
| `initial_sse`, `initial_sse_per_point` | Total and mean squared distance to the starting centers, before any Lloyd updates. Lower values indicate a better start for the K-means objective. |
| `final_sse`, `final_sse_per_point` | Total and mean squared distance to the centers returned by Lloyd. Lower values indicate a better fit under this objective. |
| `occupied_clusters` | Number of distinct cluster assignments at the end. A value below `k` means some returned centers have no assigned rows. |
| `lloyd_iterations` | Number of center-update and reassignment steps, excluding the initial assignment to seed centers. |
| `converged` | True if assignments stabilized within the configured iteration limit. A stabilized fit is a local solution. |

SSE depends on feature scale and the chosen value of `k`. Compare it within the same dataset representation and setting. On contaminated data, use inlier metrics alongside full-data SSE because dedicating a center to distant contaminants can reduce the full objective.

### Inlier recovery, outliers, and rare groups

These metrics use the generator's labels. Norm25 and the synthetic mixtures provide these labels. The Spam target identifies email class and supplies no generating cluster labels.

| Field | Definition and interpretation |
| --- | --- |
| `inlier_sse_per_point` | Mean squared distance to the fitted centers using only rows whose label is at least zero. Lower is better. The fitted centers still come from the full input. |
| `inlier_ari` | Adjusted Rand index between the true and fitted inlier partitions. It measures pairwise assignment agreement adjusted for chance and is invariant to cluster ID permutations. A score of 1 means identical partitions, around 0 corresponds to chance-level agreement, and negative values are possible. Computed when fitted and true center counts match. |
| `mean_centroid_error` | Match fitted centers to generating means one-to-one by minimizing total Euclidean distance. Report the mean matched distance in the input's units. Lower is better. Computed when center counts match. |
| `outlier_seed_rate` | Selected seed rows labeled as injected contaminants, divided by the number of selected seeds. Lower means fewer centers spent on contaminants during seeding. |
| `inlier_seed_coverage` | Number of distinct true inlier components represented by the selected rows, divided by the true component count. Higher means more components have an initial seed. |
| `rare_seeded` | 1 if at least one seed belongs to the genuine rare component, otherwise 0. Its mean is the fraction of trials that seeded that group. |
| `rare_f1` | F1 for the genuine rare component after fitting, using inlier rows only. The evaluator first matches true and predicted clusters one-to-one to maximize the sum of per-component F1 scores. The rare component's F1 is twice its overlap with the matched cluster divided by the sum of their sizes. An unmatched rare component scores 0. Higher is better. |

The seed-selection fields require selected row indices, so they are absent for `oracle`. Rare-group fields are defined for scenarios with `rare_fraction`. Unavailable metrics may be missing from that run file's header or blank for individual runs.

### Time and computational work

| Field | What it counts |
| --- | --- |
| `seed_time_ns` | Elapsed initialization time in nanoseconds, including RNG setup and selecting starting centers. The oracle records zero seeding time. |
| `lloyd_time_ns` | Elapsed time spent fitting Lloyd from the starting centers, in nanoseconds. |
| `total_time_ns` | Seeding time plus Lloyd time. The paper comparison converts it to seconds. |
| `seed_distance_evaluations` | Number of row-to-center distances evaluated during seeding. Uniform seeding counts zero. Greedy k-means++ evaluates multiple candidates, which can increase seeding work. |
| `lloyd_distance_evaluations` | Ordinary Lloyd counts `n × k × (lloyd_iterations + 1)`, including the initial assignment. Compressed Lloyd counts distinct-row candidate checks it actually starts, including checks that stop early, plus final residual calculations. Its count excludes distances between centers. |

Data loading, warm-up, evaluation-only distance calculations, and writing output files fall outside the timed phases. Intrusion also prepares the compressed data and warms up the Numba kernels before timing. Runtime comparisons across machines or optimizer backends depend on those implementation differences.

## Reading the output files

The [pool-pruning pilot](../../../results/pool_pilot/README.md) adds `pool_indices`, `rare_in_pool`, `rare_retention`, and ambiguity flags to raw runs. `seed_indices` and `rare_seeded` refer to the retained starting centers after pruning. The summed distance evaluations and runtime with cutoff setup amortized across all starts appear in `distance_evaluations_amortized` and `time_ns_amortized`. The pilot also writes `pool_deltas.csv` for direct paired comparisons that share a pool or a starting center set.

The [protection ablation](../../../results/pool_protection/README.md) records `protection_strength`, whether any seed is an outlier (`outlier_seeded`), and the trim fraction for each fit. `start_method` identifies fits sharing the exact starting centers. When configured, `selection_cutoff_multiplier` gives every method the same capped-SSE scoring cutoff on a dataset, including methods that use a different pruning cutoff.

The coherent-cell pilot records the higher squared-loss cap in `coherent_pruning_cutoff`. With `observe_coherent_groups` enabled, `coherent_group_count` counts coherent groups in the full pool, `group_alert` indicates plausible competition for the final center, and `competing_candidates` lists zero-based representative rows. `group_alert_has_outlier` and `group_alert_has_rare` use generator labels to check the representatives. Pool arms with the same candidate rows share these observations. [Coherent-cell protocol and alert audit](../../../results/coherent_pool/README.md)

`tail_proposals` counts final pool draws made using local neighbor support. `tail_has_rare` and `tail_has_outlier` check those replacement rows using generator labels. `rare_in_pool` and `pool_has_outlier` cover the full pool. `proposal_distance_evaluations` counts the pairwise distances between tail candidates and is included in `seed_distance_evaluations`. [Local-support protocol](../../../results/tail_pool/README.md)

Pick rows include `pick_branch`, `pick_source`, and `pick_reason`. `picked_sse` is 1 for the SSE branch and 0 for the constant-cap branch. `pick_time_ns` measures the local support calculation and rule evaluation. Pick's total time includes both prunings, one pool, and one Lloyd fit. Its fit metrics match the selected control on the same trial. [Pick protocol](../../../results/pool_pick/README.md)

For Spambase transfer validation, `clean_reference_ari` compares the fit's partition of the original rows against a fixed clean Lloyd fit. `mean_clean_reference_center_shift` matches centers by minimum total Euclidean distance and averages those distances. `inlier_sse_per_point` measures the fit on the original feature rows. Outlier metrics use the known injected-row labels. [Transfer protocol](../../../results/transfer_validation/protocol.md)

For the multiple-rare-group experiment, `rare_labels` identifies the ordered genuine groups and `rare_f1_by_group` gives their individual post-Lloyd F1 scores. `rare_f1` is their mean and `rare_f1_min` is the lowest. `all_rare_in_pool` and `all_rare_seeded` check coverage before and after pruning. `rare_added_after_shared_prefix` counts groups introduced after the 13 identical mixed draws. `rare_added_by_replacements` counts only groups absent before the local-support draws. [Multiple rare groups protocol](../../../results/multi_rare/protocol.md)

| File | Contents |
| --- | --- |
| `runs.csv` | One row per fit. The run identifiers include the scenario, dataset seed, `k`, 1-based trial number, method, and derived run seed. The row also records dataset size, dimensionality, and the number of injected outliers. `seed_indices` stores zero-based input row indices in selection order. |
| `summary.csv` | Run count, mean, median, sample standard deviation, minimum, and maximum for each available summary metric, grouped by scenario, `k`, and method. Standard deviation is blank with a single value. Use raw rows for convergence flags and unnormalized SSE totals. |
| `paper_comparison.csv` | Mean and minimum final SSE per point and mean total time. Contains the published uniform baseline and published k-means++ reduction, alongside the measured values and reduction. Produced for configs with a paper reference. |
| `paired_deltas.csv` | Robustness comparisons with vanilla k-means++ on the same scenario, dataset seed, `k`, and trial. Values are method minus baseline in the metric's own units. |
| `config.json`, `metadata.json` | Replay settings and provenance, including matrix shapes and hashes, software versions, and run count. Runs with a paper comparison also save `paper_reference.json`. |

**Paper comparison.** Reduction is `100 × (1 − kmeans_pp_value / uniform_value)`. A positive reduction means k-means++ achieved a lower SSE or runtime. The improvement gap is the measured reduction minus the published reduction, in **percentage points**. For the minimum SSE row, the minimum is taken independently over the starts for each method.

**Paired robustness comparison.** The runner averages trial differences within each dataset seed, then averages those dataset-level means. It bootstraps the dataset-level means **4,000** times and reports the 2.5th and 97.5th percentiles. The interval is blank with only one dataset seed. A positive ARI or rare F1 delta favors the method, while a negative inlier SSE or outlier seed-rate delta favors it on that metric. A seed-rate delta of `−0.05` means a decrease of five percentage points.
