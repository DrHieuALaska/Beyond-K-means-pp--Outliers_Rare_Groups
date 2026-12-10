# Pool protection and trimming ablation

This follow-up uses the same ten scenario definitions as the [pool-pruning pilot](../pool_pilot/README.md). All pool methods start from the same 15 candidates on each trial. Proposal sampling cycles through uniform draws and capped weights with factors 1, 2, and 8. The squared-distance scale `s` is the median residual of the same deterministic pilot used in the earlier study.

## Soft protection rule

The rule assesses each candidate's initial full-pool Voronoi cell. A cell qualifies when it contains at least five rows and at least 90% lie within `2√s` of its candidate. At each backwards pruning step, removing a qualified candidate costs an extra `0.1 × s × n/k` when its nearest other surviving candidate is at least `4√s` away. The extra loss is finite and pruning still returns exactly five centers. The gate uses features only. Rare and outlier labels are used for evaluation.

## Calibration and confirmation

1. **Pruning.** Compare SSE, capped SSE at `0.5s`, and capped SSE at `4s`, each with and without protection. Use ordinary Lloyd and five paired starts on each calibration dataset (seeds 8101–8104). For each protected cap, compare it with the same unprotected cap. Prefer an improvement of at least 0.02 macro rare F1, at most 0.02 loss in clean 30D ARI and severe diffuse ARI, and at most 5 percentage points more starts that seed an outlier in the severe compact case. Choose the smallest sum of shortfalls, breaking ties by higher rare F1 gain.
2. **Trimming.** Keep the selected protected cap, its unprotected counterpart, SSE pruning, and the unprotected cap of `4s`. Compare 0%, 1%, 2%, and 5% trimming from identical starts on the calibration data, including the cap-1 greedy reference. For the protected method, select the trim fraction with smallest combined ARI shortfall beyond 0.02 on clean 30D and the two severe outlier cases. The references are SSE with ordinary Lloyd on clean data and unprotected capped pruning at `4s) with 5% trimming in the severe cases. Break ties by higher mean rare F1 and then less trimming.
3. **Confirmation.** Freeze the chosen cap and trim fraction and use ten starts on each fresh dataset (seeds 8301–8308). Compare the protected and unprotected arms at the selected trim fraction, with SSE and the strong remote-outlier references. Also rank the same ten finished fits for each method by capped SSE at a common `4s`, including cap-1 greedy with 5% trimming. Keep both mean-over-starts and selected-fit results.

For a general pipeline recommendation, the confirmation compares a protected arm against its matched unprotected arm for at least 0.02 mean rare F1 gain, against SSE with ordinary Lloyd for a rare F1 loss of at most 0.03, and against the remote-outlier reference for a loss of at most 0.02 ARI in each severe case. Wall times and distance counts include cutoff setup once per dataset amortized over all starts when needed for pruning or protection. The capped restart ranking also needs that setup for a baseline that only used full-data SSE during fitting.

Replay from the repo root with the saved configs.

```powershell
python -m kmeans_bench configs/robustness/pool_protection_calibration.json --output results/pool_protection/pruning_calibration
python experiments/robustness/select_pool_protection.py pruning
python -m kmeans_bench configs/robustness/pool_protection_trim_calibration.json --output results/pool_protection/trim_calibration
python experiments/robustness/select_pool_protection.py trim
python -m kmeans_bench configs/robustness/pool_protection_heldout.json --output results/pool_protection/heldout
python experiments/robustness/select_pool_restarts.py
```

The selector writes new files at the shown experiment paths. An independent replay can reuse the saved configs with new output folders.

## Pruning calibration results

| Objective | Rare F1 without protection | Rare F1 with protection | Rare seeds kept given a rare row in the pool, off → on | Compact outlier starts, off → on |
| --- | ---: | ---: | ---: | ---: |
| SSE | 0.341 | 0.341 | 27/40 → 27/40 | 90% → 90% |
| Capped SSE, `0.5s` | 0.317 | 0.333 | 0/40 → 2/40 | 90% → 90% |
| Capped SSE, `4s` | 0.202 | 0.210 | 5/40 → 6/40 | 0% → 5% |

The smallest shortfall belonged to the protected `0.5s` cap. Its 0.016 rare F1 gain was below the 0.020 target, and none of the arms met all pruning guardrails. On mirrored 5% rare data, this protection setting lowered rare F1 from 0.486 to 0.437 while increasing outlier starts from 0% to 5%. The unprotected `4s` case remained the strongest remote-outlier reference and went into trim calibration as well. [Raw runs](pruning_calibration/runs.csv) · [Selection table](protection_selection.csv) · [Paired deltas](pruning_calibration/pool_deltas.csv)

## Trim calibration results

| Trim fraction on protected `0.5s` | Compact ARI | Diffuse ARI | Clean 30D ARI | Mean rare F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.722 | 0.919 | 0.832 | 0.333 |
| 1% | 0.723 | 0.899 | 0.832 | 0.222 |
| 2% | 0.725 | 0.888 | 0.832 | 0.214 |
| 5% | 0.731 | 0.952 | 0.832 | 0.166 |

The 5% trim had the smallest combined shortfall and was frozen for confirmation. The protected arm fell short on compact recovery and clean 30D. The unprotected `4s` reference reached 0.968 compact ARI with 5% trimming and 1.000 clean 30D ARI. Even 1% trimming dropped F1 on the clean, separated 1% rare case from 0.550 to 0.099 for the protected arm, retaining just 5.0% of the genuine rare rows on average. [Raw runs](trim_calibration/runs.csv) · [Selection table](trim_selection.csv) · [Paired deltas](trim_calibration/pool_deltas.csv)

## Fresh-seed confirmation

The two capped arms at `0.5s` share the same candidate pools and trimming fraction. The table reports the mean over ten starts per dataset. The rare F1 column averages six scenarios equally.

| Method | Clean 30D ARI | 5% compact ARI | 5% diffuse at 16r ARI | Mean rare F1 |
| --- | ---: | ---: | ---: | ---: |
| SSE prune, ordinary Lloyd | 1.000 | 0.720 | 0.756 | 0.406 |
| Capped `0.5s`, ordinary Lloyd | 0.812 | 0.720 | 0.936 | 0.288 |
| Capped `0.5s` with protection, ordinary Lloyd | 0.822 | 0.720 | 0.936 | 0.299 |
| Capped `0.5s`, 5% trim | 0.812 | 0.790 | 0.955 | 0.141 |
| Capped `0.5s` with protection, 5% trim | 0.822 | 0.777 | 0.955 | 0.157 |
| Capped `4s`, ordinary Lloyd | 1.000 | 0.721 | 0.967 | 0.309 |
| Capped `4s`, 5% trim | 1.000 | 0.961 | 0.967 | 0.149 |
| Cap-1 greedy, 5% trim | 0.926 | 0.837 | 0.855 | 0.193 |

**Protection saved some rare seeds.** Given a rare row in the 15-candidate pool, the soft rule raised rare seeding from **0/203 to 17/203** for `0.5s`. SSE kept a rare seed in **119/203** of the same pools. With 5% trimming, the protected arm gained **0.015 [0.002, 0.030]** F1 over its unprotected counterpart, below the 0.020 target on the point estimate. It retained **16.5%** of rare rows on average. The intervals resample the eight dataset seeds after averaging the paired trials.

**Protection also kept more compact outliers.** The fraction of starts with an outlier rose from **72.5% to 77.5%**, and mean compact ARI with trimming fell from **0.790 to 0.777**. Relative to the unprotected `4s` reference with trimming, the protected arm's compact ARI difference was **−0.184 [−0.205, −0.164]**. It also fell short on clean ARI and rare F1 versus SSE with ordinary Lloyd. On the compact case it averaged **42.8 ms** per start including setup, versus **20.1 ms** for the `4s` reference.

**Capped restart selection remains useful on remote outliers.** On the 5% compact case, the capped score selected fits with mean **0.967 ARI** from ten starts for both cap-1 greedy with trimming and the unprotected `4s` prune with trimming. Ranking the same fits by ordinary SSE gave **0.725** and **0.905**, respectively. The ten fits and cutoff setup averaged about **0.20 s** for each method on this machine. In the 1%-rare case with 10% contamination, both selectors gave **zero rare F1** for every stochastic method.

The tested protection rule fell short of both the rare F1 and compact ARI guardrails. The unprotected `4s` prune with trimming gave reliable remote-outlier recovery per start, while SSE with ordinary Lloyd gave stronger mean rare F1.

All **14,080 fits converged**. Verification confirmed identical pools across pruning arms, identical starts across trim levels, the shared cutoff for ranking, and eight unseen dataset seeds for confirmation. All 600 overlapping unprotected pruning fits also reproduced the earlier calibration's selected seeds, recovery scores, and iteration counts. [Held-out runs](heldout/runs.csv) · [Summary](heldout/summary.csv) · [Paired deltas](heldout/pool_deltas.csv) · [Restart choices](restart_choices.csv)
