# k-means++ reproduction and robustness benchmark

This project reproduces the Cloud, Norm25, Intrusion, and Spam experiments from Arthur and Vassilvitskii's 2007 paper and studies how different seeding methods handle remote outliers and genuine rare clusters. Every experiment runs from a JSON config and saves one row per trial.

## Run the experiments

From the repository root, create an environment and install the pinned milestone dependencies. The recorded runs used Python 3.14.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
```

The package also supports a compatible dependency resolution through `python -m pip install -e .` on Python 3.11 or newer.

| Experiment | Config | Scope |
| --- | --- | --- |
| Cloud | `configs/reproduction/cloud.json` | Original unscaled data, 20 trials at each of `k = 10, 25, 50` |
| Norm25 | `configs/reproduction/norm25.json` | Reconstructed historical dataset, same trial grid |
| Spam | `configs/reproduction/spam.json` | Archived 58-column representation, same trial grid |
| Spam features only | `configs/reproduction/spam_features.json` | 57 features with the spam target removed, same trial seeds |
| Intrusion | `configs/reproduction/intrusion.json` | All 494,019 rows and 35 columns of the authors' archived matrix, same trial grid |
| Remote outliers | `configs/robustness/remote_outliers.json` | 26 cases across 2, 5, 15, and 30 dimensions, including clean controls and diffuse contamination alongside genuine rare groups |
| Rare clusters | `configs/robustness/rare_clusters.json` | 25 cases varying dimension, rare-group size and separation, and contaminant size and distance |
| Pool-pruning pilot | `configs/robustness/pool_pilot.json` | Ten held-out cases comparing SSE and capped pruning on identical pools, with ordinary and trimmed Lloyd |
| Coherent-cell pruning | `configs/robustness/coherent_pool_heldout.json` | Nine recovery cases comparing coherence-dependent and constant caps against direct seeders |
| Ambiguity alerts | `configs/robustness/coherent_pool_ambiguity.json` | Five compact or mirrored cases used to evaluate the alert |
| Local-support pool proposals | `configs/robustness/tail_pool_heldout.json` | Same-size pools with a replacement draw that favors distant rows with nearby neighbors |
| Pick selector | `configs/robustness/pool_pick_heldout.json` | Label-free selection between the SSE and capped prunings of one enriched pool |
| Frozen transfer validation | `configs/robustness/transfer_elongated.json`, `configs/robustness/transfer_spambase.json` | Fixed Pick rule on elongated Student-t mixtures and real Spambase features with injected contaminants |
| Multiple rare groups | `configs/robustness/multi_rare_replacements.json` | Zero, one, and two replacement draws for cases with zero, one, or two genuine rare groups |

```powershell
.venv\Scripts\python -m kmeans_bench configs/reproduction/cloud.json
.venv\Scripts\python -m kmeans_bench configs/reproduction/norm25.json
.venv\Scripts\python -m kmeans_bench configs/reproduction/spam.json
.venv\Scripts\python -m kmeans_bench configs/reproduction/spam_features.json
.venv\Scripts\python -m kmeans_bench configs/robustness/remote_outliers.json
.venv\Scripts\python -m kmeans_bench configs/robustness/rare_clusters.json
.venv\Scripts\python -m kmeans_bench configs/robustness/pool_pilot.json
```

Use `--output <new-directory>` to choose a destination. By default, the runner creates `results/<name>/<UTC-run-id>/`. The first Cloud run downloads the [original UCI data file](https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/taylor/cloud.data) into `data/cache/cloud.data` and checks the raw file against a pinned SHA-256. For an offline run, place the same file in that directory or use `--data-dir` to point to an existing copy. Norm25 is generated locally.

Both Spam configs download and verify the same UCI file, cached as `data/cache/spambase.data`. Its 4,601 rows were checked against the authors' archived matrix in the original order. The paper comparison keeps all 58 columns, including the binary spam target. The features-only variant removes the target and compares methods within that 57-dimensional feature space. [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase) · [Original test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip)

Intrusion uses the optional Numba dependency. To run it in the same environment as the other experiments, install the `intrusion` extra and start the config.

```powershell
.venv\Scripts\python -m pip install -e ".[intrusion]"
.venv\Scripts\python -m kmeans_bench configs/reproduction/intrusion.json
```

The loader checks the authors' ZIP against a pinned SHA-256 and reads `intrusion_input.txt` from it. For an offline run, put the same ZIP in `data/cache/kMeansppTest.zip`. Intrusion seeds from the full row list and fits Lloyd on distinct rows weighted by their multiplicities. Triangle-inequality bounds skip distances when they certify the previous assignment. The optimizer uses up to four Numba threads and keeps the previous center of each empty cluster. Compression and compilation fall outside per-trial timing. [Authors' test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip)

To replay a run, pass its saved `config.json` to the same command. Its historical reference values are copied into the result directory when applicable. The result metadata records package versions, source and dataset hashes, and the active numerical thread pools. Wall-clock measurements vary by machine and load.

To define another experiment, copy a config and give it a new `name`. Use `k`, `methods`, `trials`, `run_seed`, and `max_iter` to set the fit protocol. Mixture configs also specify `n_inliers`, `data_seeds`, and a list of `scenarios`, each with its own `id`, `dimension`, and `contamination`. The mixture generator uses five components. Historical configs can include a `paper_reference` JSON path relative to the config file.

## Repository layout

```text
src/kmeans_bench/
  __main__.py       CLI and output writing
  config.py         configuration validation
  datasets/         historical inputs, controlled mixtures, dataset manifests
  initialization/   uniform, original D², greedy D², and capped D² sampling
  optimization/     shared Lloyd iterations
  evaluation/       trials, metrics, summaries, and paper comparisons
configs/
  reproduction/     historical configs, Spam feature sensitivity, and published table values
  robustness/       remote-outlier and rare-cluster configs
tests/              dataset, optimizer, and replay checks
results/milestone/  raw results, summaries, and findings from the recorded runs
```

## Add an initializer

Each built-in seeding method has its own class in `initialization/`. They share the `Initializer` interface. The three distance-weighted methods reuse the nearest-distance update loop in `distance_weighted.py` and supply their own sampling rules.

For an independent strategy, create a module such as `src/kmeans_bench/initialization/farthest_first.py` and implement `_seed` on `Initializer`. This example starts at a random row, then selects the row farthest from its nearest selected center.

```python
import numpy as np
from scipy.spatial.distance import cdist

from kmeans_bench.initialization import Initializer, Seeding


class FarthestFirstInitializer(Initializer):
    def _seed(self, points, k, rng):
        indices = [int(rng.integers(len(points)))]
        nearest = np.full(len(points), np.inf)
        for _ in range(k - 1):
            distances = cdist(points, points[[indices[-1]]], metric="sqeuclidean")[:, 0]
            np.minimum(nearest, distances, out=nearest)
            nearest[indices[-1]] = -np.inf
            indices.append(int(nearest.argmax()))
        return Seeding(tuple(indices), len(points) * (k - 1))
```

Set the following fields in an experiment config. The runner imports the class from the active Python environment and uses `farthest_first` as the name in the output CSVs.

```json
{
  "methods": ["kmeans_pp", "farthest_first"],
  "initializers": {
    "farthest_first": {
      "class": "kmeans_bench.initialization.farthest_first:FarthestFirstInitializer"
    }
  }
}
```

Use the optional `options` object inside a class specification to pass keyword arguments to its constructor. A strategy receives the run's random generator and returns `k` distinct input row indices and the number of distance evaluations. Keep the input points and strategy configuration read-only across runs. The built-in method names, `cap_factor`, and `greedy_local_trials` still work in existing configs.

## Experimental protocol

### Paper reproduction

Cloud uses the first 1,024-row block of the UCI file. Norm25 recreates the archived generator, including its random sequence and Gaussian CDF interpolation. The archived generator assigns 400 points to each of 25 centers. At the generating centers, the reconstructed dataset gives a potential per point of 15.5698 at archived precision. [Original test archive](https://web.archive.org/web/20120403105204id_/http://www.stanford.edu/~darthur/kMeansppTest.zip)

The two methods use fresh initialization seeds and share the optimizer selected for each dataset. Lloyd stops when assignments stabilize or the config's `max_iter` is reached. It keeps the previous center of each empty cluster, whereas the historical implementation drops empty clusters. The recorded `occupied_clusters` and `converged` fields make these cases visible. The comparison uses the paper's rounded mean and minimum final SSE per point and mean total time. Interpret absolute timing differences in light of the hardware and implementation. [Paper, Tables 1–4](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)

### Robustness

Each scenario uses 5,000 inliers from five spherical Gaussian components with unit coordinate variance. For each of eight dataset seeds, uniform, vanilla k-means++, greedy k-means++, four capped variants, and two capped-greedy variants get ten starts with shared first seeds. Lloyd runs once per generated dataset from the true means as a diagnostic. Cases with the same inlier parameters and data seed reuse their inlier points and labels. Method order is shuffled reproducibly within each trial.

- **Remote outliers.** The inlier RMS radius is `r = √d`. For `single`, `diffuse`, and `compact`, `distance_rms` sets the distance to the nearest generating mean in units of `r`. A single outlier uses that distance. Diffuse outliers extend up to another `0.1r`. Compact outliers have Gaussian jitter around a location at the target distance. For diffuse and compact contamination, `fraction` specifies the outlier share of all rows. The metadata records the realized distances and fraction.
- **Rare clusters.** `rare_fraction` specifies the rare group's share of inliers. `rare_distance_rms` sets its mean's distance to the nearest common mean, with a default of `√13r`. In a `matched` case, a Gaussian contaminant lies opposite the rare group and has the same covariance. It defaults to the rare group's count and separation. Optional `fraction` sets its share of all rows and optional `distance_rms` sets its own mean's distance to the nearest common mean in units of `r`. The exact fraction can vary slightly with integer counts.
- **Capped seeding.** The candidate weight is `min(D², cap_factor × median(positive D²))`, recomputed after each chosen center. The sweep uses cap factors 1, 2, 4, and 8. The run files label cap 4 `capped_pp` and use `capped_pp_1`, `capped_pp_2`, and `capped_pp_8` for the other settings. Greedy seeding draws `2 + floor(log(k))` candidates per step by default. [Related work on capped seeding](https://arxiv.org/html/2309.02710)
- **Capped-greedy seeding.** `capped_greedy_pp_1` and `capped_greedy_pp_8` draw candidates with capped weights and keep the candidate that gives the lowest full-data SSE. At `k = 5` each uses three candidates per step, like ordinary greedy k-means++. Both methods use the same Lloyd optimizer as the baselines.

### Result files

| File | Contents |
| --- | --- |
| `runs.csv` | One row per fit, with data seed, start seed, selected row indices, initial and final SSE, timing in ns, iterations, distance evaluations, and available recovery metrics |
| `summary.csv` | Run counts, means, medians, sample standard deviations, minima, and maxima by scenario, `k`, and method |
| `paper_comparison.csv` | Published and observed metrics, improvements over uniform seeding, and the gap in percentage points |
| `paired_deltas.csv` | Method minus vanilla k-means++ on paired trials. The intervals bootstrap dataset-level mean differences, using 4,000 resamples. |
| `metadata.json` | Source and dataset hashes, realized contamination, environment, and run count |

Inlier ARI compares the nearest-center partition with generating labels after removing injected rows from the evaluation. Inlier SSE uses those same rows and the centers fitted on all points. Rare-cluster F1 uses a one-to-one matching that maximizes the sum of per-component F1 scores. Undefined metrics are blank in the CSV. Original and capped seeding count distances needed to select the centers. Distance calculations solely for reporting the initial SSE fall outside the recorded algorithm time and counters.

See the [milestone results, including the capped-greedy comparison](results/milestone/README.md) and the [cap sweep used to select the two hybrid settings](results/robustness_cap_sweep/README.md).

The pool-pruning pilot starts from 10 or 15 candidate rows drawn by cycling through uniform sampling and caps 1, 2, and 8. Backward elimination reduces each pool to five centers under either full-data SSE or capped SSE. The runner then compares ordinary and 5% trimmed Lloyd from identical starting centers. [Pilot protocol and results](results/pool_pilot/README.md)

The protection ablation varies the pruning cap and a finite removal penalty on identical 15-candidate pools, calibrates the trim fraction, and confirms the settings on fresh datasets. [Protection and trimming results](results/pool_protection/README.md)

The coherent-cell pilot tests a higher pruning cap for rows represented by a compact pool cell. It measures rare recovery on fresh datasets and evaluates the ambiguity alert separately on compact and mirrored cases. [Protocol, findings, and raw runs](results/coherent_pool/README.md)

The local-support pilot compares candidate coverage, retained seeds, and final rare F1 across three pruning objectives. A separate run checks how the replacement draw affects the existing alert. [Local-support protocol and results](results/tail_pool/README.md)

Pick compares the two candidate starts using support around the centers where they differ. The benchmark records the chosen branch alongside both controls and charges Pick for evaluating both starts before Lloyd. [Selector protocol and results](results/pool_pick/README.md)

The transfer validation fixes the Pick rule before changing the generator and data source. It evaluates ground-truth recovery on elongated mixtures and clean-reference stability on standardized Spambase features. [Frozen protocol and results](results/transfer_validation/README.md)

The multiple-rare-group experiment measures whether the number of known rare groups gives a useful replacement-draw budget. It follows the same groups through pool construction, both pruning objectives, and ordinary Lloyd. [Multiple rare groups results](results/multi_rare/README.md)
