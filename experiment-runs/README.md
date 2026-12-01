# Experiment runs

This folder contains the files produced by the CPU experiments and synthetic demos. Start with the relevant run.

| Run | Prepared data | Model outputs |
| --- | --- | --- |
| One epoch on COADREAD fold 0 | [Quick cohort](coadread-quick/coadread/) | [Training](coadread-quick/rna-baseline/train/) · [Validation](coadread-quick/rna-baseline/validation/) · [Patient split](coadread-quick/rna-baseline/split.json) |
| Five epochs per fold on COADREAD | [Five-fold cohort](coadread-five-fold/coadread/) | [Fold folders](coadread-five-fold/rna-baseline/) · [Aggregate validation](coadread-five-fold/rna-baseline/validation/cross_validation.json) |
| Synthetic demonstrations | Inputs are generated in the demo scripts | [Attention heatmap](demos/attention/attention-weights.png) · [Multimodal training report](demos/synthetic-multimodal.json) |

## Prepared data

Each COADREAD run includes a `coadread/` directory. The two runs use the same released cohort.

| File | Meaning |
| --- | --- |
| `expression.npy` | Expression matrix with 296 patient rows and 4,999 gene columns |
| `manifest.json` | Patient and gene ordering for the matrix, survival labels, pathway definitions, slide feature filenames, and data provenance |
| `splits/fold_N.json` | Released training and validation case IDs for each fold, numbered 0 through 4 |
| `excluded_patients.json` | Released split cases omitted because the RNA table lacked their measurements |
| `slides.csv` | Case-to-slide filename mapping |
| `data-provenance.json` in the run directory | Source commit and SHA-256 hashes of the released input files |

The expression matrix is shared within each cohort copy. Each fold’s split file identifies which rows its model used for training or validation. Training and validation are disjoint within each fold. Across the five folds, every retained patient appears in validation exactly once. This experiment has no independent test cohort.

## Files inside a fold

| File | Meaning |
| --- | --- |
| `split.json` | Exact case IDs used by the run |
| `config.json` | Model and preprocessing settings |
| `history.json` | Training loss and validation performance by epoch |
| `train/metrics.json` and `train/predictions.csv` | Final-model scores and predictions for patients used to fit the model |
| `validation/metrics.json` and `validation/predictions.csv` | Final-model scores and predictions for held-out patients |
| `training_and_survival.png` | Learning curves and validation survival plot |
| `model.pt` and `latest.pt` | Locally generated PyTorch files for inference and for resuming a run |

The prediction CSV gives the TCGA case ID, follow-up or event time in months, censoring flag, model risk score, negative log-likelihood, and four survival probabilities. A censoring flag of 1 indicates the disease-specific event was unobserved through the recorded follow-up. The `.pt` checkpoints are excluded by the repository’s Git rules. Use the [root instructions](../README.md#run-the-project) to regenerate them.
