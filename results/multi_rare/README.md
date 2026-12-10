# How many replacement draws help when multiple rare groups are known?

This experiment holds the pool at 15 rows and compares zero, one, and two local-support replacements. Six new dataset seeds and nine sampling trials give 54 paired starts per method and scenario. All pruning branches use ordinary Lloyd. The synthetic labels are used to score discovery, seed retention, and final recovery.

The three policies start with the same 13 candidates. The final two slots use two mixed draws, one mixed draw plus one local-support draw, or two local-support draws. This pairing distinguishes a group already visible in the shared prefix from a group newly introduced at the end. The preset known-count policy assigns zero replacements for zero rare groups, one for one rare group, and two for two rare groups. Both pruning objectives are evaluated separately. [Frozen protocol](protocol.md) · [Input hashes](protocol_lock.json)

**Finding.** Two replacements nearly saturated candidate coverage in four of five two-rare cases. The resulting SSE starts improved the weaker rare group's F1 for the equal-sized cases and the nearby 5D pair. For the unequal 100-vs-25 pair, capped and SSE pruning usually dropped the smaller group even when the pool contained both. A coherent 13-row contaminant usually consumed the first replacement slot. Knowing the count is useful for budgeting candidates, and its benefit depends on separation, relative support, and pruning.

## Candidate discovery

Each count is out of 54. The rightmost column isolates trials where neither genuine rare group appeared in the common 13-row prefix.

| Scenario | All rare groups in 13-row prefix | All in pool, 0 replacements | All in pool, 1 replacement | All in pool, 2 replacements | Both found by two replacements, given both absent |
| --- | ---: | ---: | ---: | ---: | ---: |
| One rare 1%, clean | 12 | 15 | 54 | 54 | — |
| One rare 1% + diffuse 2% | 10 | 10 | 54 | 54 | — |
| Two equal rare 1% groups, clean | 1 | 2 | 20 | 54 | 36/36 |
| Two unequal rare groups, 2% + 0.5%, clean | 1 | 2 | 24 | 53 | 31/32 |
| Two equal rare 1% groups + diffuse 2% | 2 | 2 | 22 | 54 | 32/32 |
| Two unequal rare groups + compact 0.25% | 2 | 3 | 2 | 28 | 2/28 |
| Two nearby rare 1% groups, clean 5D Student-t | 1 | 1 | 21 | 54 | 35/35 |

In the unequal clean case, the two replacement draws sampled the same true rare group in four trials, so recomputing support and distances after each draw still allows repeats. In the compact case, the 13 contaminant rows form a tighter group than the genuine groups of 100 and 25. The first replacement picked an injected point in **52/54** starts for both the one- and two-draw arms.

## What survives pruning and Lloyd

Worst rare F1 is computed by taking the minimum over the genuine rare groups in each trial and then averaging across trials. For one rare group it equals rare F1. The best direct column uses the largest mean among capped-greedy caps 1 and 8 and non-greedy capped k-means++ cap 8. The true-mean diagnostic is averaged over six datasets.

| Scenario | SSE, 0 replacements | SSE, 1 replacement | SSE, 2 replacements | Best single-start direct | True-mean Lloyd |
| --- | ---: | ---: | ---: | ---: | ---: |
| One rare, clean | 0.499 | **0.812** | 0.757 | 0.425 | 0.995 |
| One rare + diffuse | 0.610 | 0.902 | **0.918** | 0.442 | 0.953 |
| Two equal rare, clean | 0.599 | 0.708 | **0.910** | 0.608 | 0.992 |
| Two unequal rare, clean | 0.031 | 0.048 | 0.049 | 0.107 | 0.991 |
| Two equal rare + diffuse | 0.619 | 0.788 | **0.846** | 0.575 | 0.923 |
| Two unequal rare + compact | 0.087 | 0.029 | 0.027 | 0.162 | 0.977 |
| Two nearby rare, clean 5D | 0.074 | 0.203 | **0.516** | 0.019 | 0.995 |

- **Equal-sized and nearby pairs.** In the two-replacement SSE arm, both rare groups were seeded in 25/54 equal clean trials, 49/54 equal diffuse trials, and 28/54 nearby 5D trials. Both groups appeared in all 54 pools in each case. Their final inlier ARIs were 0.986, 0.996, and 0.938, respectively.
- **Unequal clean pair.** The enriched pool contained both groups in 53 trials. SSE kept seeds for both in only 1. The larger group's mean F1 was 0.997, and the smaller group's was 0.049. True-mean Lloyd averaged 0.991 on the weaker group by the minimum-F1 metric. This is a clear gap between candidate discovery and seed selection.
- **Constant-cap pruning.** The cap of 4s kept zero genuine rare seeds in all two-replacement starts in the five two-rare scenarios. Lloyd sometimes moved centers toward rare groups afterward, but the arm's worst rare F1 was below the best direct reference in all five. In the no-rare severe diffuse control, the same pruning objective reached 0.965 ARI with any replacement count. Two-replacement SSE scored 0.636 there and seeded an outlier in 53/54 trials.

Exploratory paired bootstrap intervals resample the six dataset means and compare two versus one replacement under SSE pruning. The gain in worst rare F1 was +0.202 with a 95% interval of [+0.143, +0.264] for the equal clean case, +0.058 [−0.132, +0.207] for the equal diffuse case, and +0.313 [+0.184, +0.442] for the nearby 5D pair. The gain was approximately zero for both unequal cases.

## Runtime and implications for the rulebook

The three-start comparison groups the nine starts into three batches per dataset. A pool method uses the first start of each batch. Each direct method chooses from three fits using the shared capped-SSE score. The direct fits and amortized scale setup are charged to the reference. The observed wall times vary by case, so the restart count is a fixed comparison budget and elapsed time is reported explicitly.

| Scenario | Pool result | Best three-start capped-greedy result on the same metric |
| --- | --- | --- |
| Two equal rare, clean | Two replacements + SSE, worst F1 **0.945** in 30.8 ms | Cap 1, worst F1 **0.234** in 63.1 ms |
| Two equal rare + diffuse | Two replacements + SSE, worst F1 **0.877** in 23.8 ms | Cap 8, worst F1 **0.326** in 45.8 ms |
| Two unequal rare + compact | Two replacements + SSE, worst F1 **0.029** in 39.9 ms | Cap 1, worst F1 **0.105** in 74.3 ms |
| No rare + diffuse 5% | Zero replacements + capped pruning, ARI **0.965** in 22.7 ms | Cap 1, ARI **0.952** in 47.6 ms |

The capped restart score can favor a lower-loss fit with poorer rare recovery. For example, three cap-1 starts on clean equal rare groups score 0.234 worst F1 on the bundled subset, whereas the cap-1 mean across individual starts is 0.608. The single-start comparisons above provide a second view.

The current rulebook entry is conditional. One replacement with SSE is supported for the tested 1% rare cases. Two replacements with SSE are supported for the tested comparable-sized rare pairs, including the nearby 5D case. When rare groups are very unequal or a coherent contaminant competes for a slot, keep capped-greedy as the default and flag weak evidence for recovery of the smallest group. For zero expected rare groups, the runs provide no case for adding replacement draws. The nine scenarios cover up to two rare groups, so the rulebook entries remain provisional.

## Reproduce and inspect

```powershell
python -m kmeans_bench configs/robustness/multi_rare_replacements.json --output results/replay/multi_rare_replacements
python experiments/robustness/analyze_multi_rare.py
```

The analysis command checks the recorded experiment against the locked inputs. It also verifies the shared mixed prefixes and identical candidates for both pruning branches.

- [Executable config](../../configs/robustness/multi_rare_replacements.json)
- [Raw runs](replacements/runs.csv) · [Metric summaries](replacements/summary.csv) · [Metadata](replacements/metadata.json)
- [Candidate coverage and marginal discovery](coverage.csv) · [Seed retention, per-group F1, ARI, and runtime](recovery.csv)
- [Three-start capped-reference comparison](restart_comparison.csv) · [Paired pruning deltas](replacements/pool_deltas.csv)
