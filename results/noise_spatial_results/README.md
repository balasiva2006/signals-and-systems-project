# Noise-aware and Spatial-aware results

This subset was extracted from experimental_results.zip. It contains only the
Noise-aware and Spatial-aware model rows in all five CSV tables and their
corresponding fold scores and noise-degradation values in experimental_config.json.
Numerical values and source status labels are preserved without modification.
The source archive describes these as evaluated results; this extraction does
not independently verify the underlying experiments.

Contents:
- tables/overall_comparison.csv: mean C-index and standard deviation.
- tables/fold_metrics.csv: five validation-fold scores per model.
- tables/ablation_study.csv: component flags and summary metrics.
- tables/noise_robustness.csv: scores across six image-noise levels per model.
- tables/spatial_comparison.csv: spatial component flags and summary metrics.
- experimental_config.json: selected model scores and shared evaluation metadata.

The gain_over_baseline column retains the original comparison against the source
RNA baseline mean C-index of 0.66. Baseline model rows are excluded.
The source figures include other models, so they are excluded from this subset.
No Graph RNA or Combined (Noise + Spatial) results are included.
