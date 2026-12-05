# Independent experimental extensions

These are unvalidated research candidates,
not demonstrated performance improvements. Run commands from the repository root
after `pip install -e .`. PyTorch, NumPy and SciPy are required.

## Files

- `graph_rna.py`: implicit pathway-sharing graph diffusion, then
  concatenate smooth and residual RNA into a three-hidden-layer survival MLP.
  Residuals retain potentially important differences, not just measurement noise.
  No patient outcomes or cohort statistics enter graph construction. Concatenation
  increases first-layer parameters; compare against a capacity-matched baseline.
- `noise_aware.py`: average clean/corrupted survival NLL plus hazard
  consistency MSE. RNA noise uses normalized units, image noise uses patient-local
  channel standard deviation. Patch masking always retains at least one patch.
  Dropout is disabled for the teacher and consistency view, and restored afterward.
  Evaluation is clean and deterministic; robustness experiments are still required.
- `spatial_filter.py` (separate spatial contribution): bounded same-slide k-nearest neighbors and a
  learned residual projection of original/neighbor-average/difference features.
  Isolated patches use their own features as the average. Zero initialization
  preserves a loaded base model's output before fine-tuning.
- `train.py`: independent single-fold training and final-epoch validation, with
  training-only normalization/time-bin fitting, histories, checkpoints, predictions
  and C-index. It does not modify or monkey-patch the original training engine.
- `test_extensions.py` (separate spatial contribution): small numerical, gradient and slide-isolation checks.

## Train each extension separately

```sh
python -m extensions.train --extension graph --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --epochs 5 --fold 0 --output experiment-runs/ext-graph-fold0

python -m extensions.train --extension noise --data experiment-runs/coadread-quick/coadread --config configs/paper.json --device cuda --epochs 5 --fold 0 --output experiment-runs/noise-aware/fold_0

python -m extensions.train --extension spatial --data experiment-runs/coadread-quick/coadread --config configs/paper.json --device cuda --epochs 5 --fold 0 --radius 512 --neighbors 8 --output experiment-runs/ext-spatial-fold0
```

Noise and spatial runs require real image feature arrays. Spatial runs additionally
require `coordinates/SLIDE.npy` aligned row-for-row with each feature array. Radius
uses level-zero pixels, not microns; select it using slide resolution. Neighborhoods
are rebuilt on the sampled training bag; validation uses all patches, so spatial
density can differ. Never connect patches from different slides.

Use `--extension rna-baseline` or `--extension survpath-baseline` with identical
settings and fresh output paths for controls. Repeat for folds 0 through 4. This
runner uses shuffled sampling, a constant RAdam learning rate and final-epoch
validation; it does not reproduce released-method weighted sampling/scheduling.

Optional noise/spatial fine-tuning: add `--initial-checkpoint PATH/model.pt` from
the original training engine. Gene order, pathways, architecture, exact split and
training-only preprocessing must match. Existing RNA-only checkpoints cannot
initialize the multimodal extensions. Extension checkpoints are distinct from
original `model.pt` and cannot be used with the original predict/explain CLI.
No resume, standalone checkpoint-inference CLI, or full reproduction claim is made.
Use persistent output storage on Colab. Do not interrupt and reuse a nonempty run.

## Noise-aware contribution and outputs

This contribution includes `noise_aware.py` and the root/extension documentation.
The spatial implementation and shared extension tests are supplied separately;
the verification command below requires that separate contribution.

Noise-aware runs require matched real image features, which are absent from the
supplied ZIP and prepared RNA cohort. No noise-aware run results are included.
With Python 3.10+, project dependencies and those features available, run the
noise command above (use `--device cpu` when CUDA is unavailable). Repeat for
folds 0 through 4 using separate `experiment-runs/noise-aware/fold_N/` folders.

For each completed run, commit only `settings.json`, `history.json`,
`metrics.json`, and `predictions.csv`. The shared runner records the arguments,
configuration, training-only preprocessing, split, and parameter count in settings.
Use noise-aware experiment names in commit messages, without member numbers.
Do not commit `extension.pt`, duplicate datasets, or old demo outputs.
Clean validation scores alone do not establish robustness improvements.

## Verify

```sh
python -m unittest extensions.test_extensions -v
```

Tune settings using training-only inner validation; outer validation is for final
comparison. Graph strength/steps, noise amplitude/consistency weight and spatial
radius/k are experimental hyperparameters. C-index gains are not guaranteed.
Noise robustness must compare all models under identical held-out perturbations;
the runner currently reports clean validation, not a robustness benchmark.
