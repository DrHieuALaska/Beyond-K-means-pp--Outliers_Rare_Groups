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

These benchmarks fit **five centers** to mixtures with **5,000 inliers**. Each scenario uses **eight dataset seeds**. On each dataset, the runner performs **10 trials for each of 13 stochastic methods** and one `oracle` fit. That gives **1,048 fits per scenario**. Lloyd uses all rows. Labels allow evaluation on the inliers and each genuine rare group. [Recorded results](../../../results/milestone/README.md#robustness)

| Config | Scenarios | Main question |
| --- | --- | --- |
| [Remote outliers](../../../configs/robustness/remote_outliers.json) | Clean controls, isolated outliers, and diffuse or compact contamination in 2, 5, 15, and 30 dimensions. **31 scenarios, 32,488 fits.** | How often do methods seed outliers, and how well do they recover the inlier groups afterward? |
| [Rare clusters](../../../configs/robustness/rare_clusters.json) | Genuine rare fractions from 0.25% to 10%, with single and paired rare groups, variations in separation, and competing contamination. **29 scenarios, 30,392 fits.** | How often do rare groups appear in the pool, get a seed, and survive Lloyd's updates? |

The inlier RMS radius is `r = √d` for these unit-variance Gaussians. Remote distances are measured to the nearest generating mean. The contamination fraction is the number of injected points divided by the total number of rows after injection. The generator records the realized fraction and distances in `metadata.json`. [Synthetic data generator](../datasets/synthetic.py)

## Methods and trial protocol

| Method | How it chooses the initial centers |
| --- | --- |
| `uniform` | Samples distinct row indices uniformly without replacement. |
| `kmeans_pp` | Starts from a uniform row. Each later center is sampled with probability proportional to its squared distance to the nearest selected center. |
| `greedy_pp` | Draws several k-means++ candidates per step and keeps the one that gives the lowest initial SSE with the centers selected so far. The default is `2 + floor(ln(k))` candidates. |
| `capped_pp_1`, `capped_pp_2`, `capped_pp`, `capped_pp_8` | Cap the squared-distance sampling weight at `cap_factor × median(positive squared distances)` with factors 1, 2, 4, and 8, respectively. |
| `capped_greedy_pp_1`, `capped_greedy_pp_8` | Draw multiple candidates with the capped weights and keep the candidate that gives the lowest full-data SSE. The default candidate count is the same as for `greedy_pp`. |
| `mixed_sse`, `mixed_cap` | Build the 15-row mixed pool and prune by SSE or constant-cap SSE. |
| `enriched_sse`, `enriched_cap` | Replace one draw per known rare group with a local-support proposal and apply the corresponding mixed-pool pruning objective. |
| `oracle` | Runs Lloyd once from the true inlier means, with all rows included in the fit. This diagnostic shows what happens when the fit starts at known good centers. |

`data_seeds` generate distinct synthetic datasets. The configured `run_seed`, requested `k`, zero-based trial index, and dataset seed determine the derived seed stored in each raw row. Within a trial, the stochastic methods receive the same derived seed. Pool branches with equal replacement counts share candidate rows. The runner shuffles method order using a separate derived random stream.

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
| `rare_seeded`, `rare_seed_count`, `all_rare_seeded` | Whether any genuine rare group got a seed, how many distinct groups got a seed, and whether every rare group got a seed. |
| `rare_f1_by_group`, `rare_f1`, `rare_f1_min` | Individual genuine rare-group scores, their mean, and their minimum per fit. The evaluator matches true and predicted clusters one-to-one by total F1 on the inliers. An unmatched group scores zero. |
| `pool_indices`, `rare_pool_count`, `all_rare_in_pool` | Candidate rows before pruning, number of genuine rare groups covered, and whether every rare group is present. |
| `replacement_draws`, `rare_added_by_replacements`, `pruning_cutoff` | Number of local-support draws, distinct rare groups introduced by those draws, and the squared-loss cap for capped pruning. |

The seed-selection fields require selected row indices, so they are absent for `oracle`. Rare-group fields apply to cases with one or more genuine rare groups. Unavailable metrics may be missing from a run file's header or blank for individual runs.

### Time and computational work

| Field | What it counts |
| --- | --- |
| `seed_time_ns` | Elapsed initialization time in nanoseconds, including RNG setup and selecting starting centers. The oracle records zero seeding time. |
| `lloyd_time_ns` | Elapsed time spent fitting Lloyd from the starting centers, in nanoseconds. |
| `total_time_ns` | Seeding time plus Lloyd time. The paper comparison converts it to seconds. |
| `time_ns_amortized`, `distance_evaluations_amortized` | Seeding and fitting work plus one share of per-dataset setup. A pool's scale prefit is divided over the configured number of starts. |
| `seed_distance_evaluations` | Number of row-to-center distances evaluated during seeding. Uniform seeding counts zero. Greedy k-means++ evaluates multiple candidates, which can increase seeding work. |
| `lloyd_distance_evaluations` | Ordinary Lloyd counts `n × k × (lloyd_iterations + 1)`, including the initial assignment. Compressed Lloyd counts distinct-row candidate checks it actually starts, including checks that stop early, plus final residual calculations. Its count excludes distances between centers. |

Data loading, warm-up, evaluation-only distance calculations, and writing output files fall outside the timed phases. Intrusion also prepares the compressed data and warms up the Numba kernels before timing. Runtime comparisons across machines or optimizer backends depend on those implementation differences.

## Reading the output files

| File | Contents |
| --- | --- |
| `runs.csv` | One row per fit. The run identifiers include the scenario, dataset seed, `k`, 1-based trial number, method, and derived run seed. The row also records dataset size, dimensionality, and the number of injected outliers. `seed_indices` stores zero-based input row indices in selection order. |
| `summary.csv` | Run count, mean, median, sample standard deviation, minimum, and maximum for each available summary metric, grouped by scenario, `k`, and method. Standard deviation is blank with a single value. Use raw rows for convergence flags and unnormalized SSE totals. |
| `paper_comparison.csv` | Mean and minimum final SSE per point and mean total time. Contains the published uniform baseline and published k-means++ reduction, alongside the measured values and reduction. Produced for configs with a paper reference. |
| `paired_deltas.csv` | Robustness comparisons with vanilla k-means++ on the same scenario, dataset seed, `k`, and trial. Values are method minus baseline in the metric's own units. |
| `config.json`, `metadata.json` | Replay settings and provenance, including matrix shapes and hashes, software versions, and run count. Runs with a paper comparison also save `paper_reference.json`. |

**Paper comparison.** Reduction is `100 × (1 − kmeans_pp_value / uniform_value)`. A positive reduction means k-means++ achieved a lower SSE or runtime. The improvement gap is the measured reduction minus the published reduction, in **percentage points**. For the minimum SSE row, the minimum is taken independently over the starts for each method.

**Paired robustness comparison.** The runner averages trial differences within each dataset seed, then averages those dataset-level means. It bootstraps the dataset-level means **4,000** times and reports the 2.5th and 97.5th percentiles. The interval is blank with only one dataset seed. A positive ARI or rare F1 delta favors the method, while a negative inlier SSE or outlier seed-rate delta favors it on that metric. A seed-rate delta of `−0.05` means a decrease of five percentage points.
