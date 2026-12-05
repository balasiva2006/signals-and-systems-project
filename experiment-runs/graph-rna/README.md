# Graph RNA results

Graph RNA validation results extracted from `survpath-completed-extension-results (1).zip`.
Only graph results are included: per-fold metrics, five-epoch histories,
patient predictions, a graph-only fold table, and a graph-only aggregate summary.
Experiment code, settings, checkpoints, controls, and other model results are excluded.

The five folds contain 296 distinct held-out patients, each appearing once.
The final-epoch mean C-index is 0.670577, with fold standard
deviation 0.102690 (ddof=0). These are validation results, with no independent test set.
C-index and mean NLL were recomputed from the prediction CSVs and matched the
saved metrics. Prediction IDs matched the source validation splits and were
disjoint from source training IDs. Each history's final C-index matched its metrics.
These checks verify the saved results' consistency; training was not rerun.

Source archive SHA-256: `1dc430f2dd8260e10e3dadfae48dafb226db3d1351c6c29f2bab7aae3ad467c2`.
