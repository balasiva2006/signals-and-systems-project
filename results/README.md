# Results

The primary result is for the **RNA-only MLP** on real TCGA COADREAD cases. The authors’ five patient folds were used, with five epochs per fold. Expression scaling and survival time-bin cutoffs were fitted using training patients within each fold. All reported validation scores use the final epoch.

| Fold | Training patients | Held-out validation patients | Validation C-index |
| --- | ---: | ---: | ---: |
| 0 | 238 | 58 | 0.837 |
| 1 | 225 | 71 | 0.573 |
| 2 | 251 | 45 | 0.577 |
| 3 | 229 | 67 | 0.669 |
| 4 | 241 | 55 | 0.691 |

The unweighted mean across folds is **0.669**, with a population standard deviation of **0.097**. The [quick run](validation/coadread-quick.json) used one epoch on fold 0 and scored **0.691**. The [five-fold report](validation/coadread-cross-validation.json) has the full-precision values. There was no independent test cohort.

## Reading the metrics

### Saved-output verification

The saved prediction CSVs were checked against each run's split IDs. Training
and validation IDs are disjoint, and all 296 patients occur exactly once in
validation across the five folds. Recomputing the censor-aware C-index from
the saved validation predictions reproduces the quick-run score
0.691056910569106 and the five-fold mean 0.6694312510381377 (population
standard deviation 0.09655898095739904).

These checks validate the archived outputs. A fresh CPU training rerun was
not performed during this integration because no Python interpreter was
installed on the integration machine. The commands in the root README
describe how to reproduce training in a Python environment.

- **C-index** measures how often risk scores correctly order comparable patients by survival outcome. Higher is better. Tied risk scores receive half credit.
- **NLL** is the average negative log-likelihood under the discrete-time survival model. It accounts for censoring.
- **Risk threshold** is the median risk among the training patients for that fold. The validation log-rank calculation uses this threshold to form two risk groups.
- **Log-rank p-value** comes from comparing the observed survival curves of the two validation risk groups.

The [experiment runs](../experiment-runs/README.md) contain the split-specific files. The [environment record](environment.json) lists the package versions used for these runs.

## Synthetic outputs

The [attention report](demos/attention-demo.json) checks block attention against a masked dense calculation. The [multimodal training report](demos/synthetic-multimodal.json) checks optimization, gradient flow, and inference with synthetic inputs. These reports establish that the demonstrated paths execute on CPU. The real-patient scores above come from the RNA baseline.
