# SurvPath for Signals and Systems

SurvPath predicts cancer-related survival by combining two measurements of a tumor: gene expression and microscope images of tissue. This course project implements the published model in PyTorch and demonstrates how spatial sampling, input-dependent weighted sums, and discrete time appear in its prediction pipeline. [Jaume et al., CVPR 2024](https://arxiv.org/abs/2304.06819)

## Quick start

Use Python 3.10 or later and run these commands from the repository root. This CPU run trains for one epoch on fold 0 using the prepared files in the repository.

```sh
python -m pip install -e .
python -m survpath train --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --fold 0 --epochs 1 --output experiment-runs/reproduced-quick
```

Use a fresh output directory for each run. The run saves validation predictions, metrics, and a locally generated checkpoint.

### Rebuild from the original release

The project runner verifies each input against the pinned source hashes. With no `--quick` flag, it trains five folds. Add `--release-dir PATH` to use an existing copy of the input files. [Source manifest](data_sources.json)

```sh
python run_project.py --output experiment-runs/reproduced-five-fold
```

## COADREAD validation results

| Run | Epochs | Training patients | Validation patients | Validation C-index |
| --- | ---: | ---: | ---: | ---: |
| Quick run, fold 0 | 1 | 238 | 58 | 0.691 |
| Five-fold run, fold 0 | 5 | 238 | 58 | 0.837 |
| Five-fold run, fold 1 | 5 | 225 | 71 | 0.573 |
| Five-fold run, fold 2 | 5 | 251 | 45 | 0.577 |
| Five-fold run, fold 3 | 5 | 229 | 67 | 0.669 |
| Five-fold run, fold 4 | 5 | 241 | 55 | 0.691 |

Each retained patient appears once in validation across the five released folds. The evaluation uses held-out patients from the same cohort.

The five-fold mean is **0.669**, with a **standard deviation of 0.097** across folds. [Quick-run metrics](results/validation/coadread-quick.json) · [Five-fold metrics](results/validation/coadread-cross-validation.json)

## Repository layout

| Location | Contents |
| --- | --- |
| [src/survpath/](src/survpath/) | Model, training, inference, and slide processing |
| [configs/](configs/) | CPU baseline and multimodal configurations |
| [experiment-runs/](experiment-runs/README.md) | Prepared cohort, fold assignments, and saved experiment outputs |
| [results/](results/README.md) | Validation summaries and links to detailed reports |
| [extensions/](extensions/README.md) | Graph RNA, noise-aware, and spatial filtering extensions |
| [SIGNAL_PROCESSING_README.md](SIGNAL_PROCESSING_README.md) | Course concepts and links to their implementation |

## Extension results

The repository records the graph RNA experiment and includes separate noise-aware and spatial-aware tables from a results archive. The archive notes describe the source and verification scope. [Graph RNA run](experiment-runs/graph-rna/README.md) ? [Noise and spatial results](results/noise_spatial_results/README.md)

## How the full model works

1. **Spatial sampling.** The slide pipeline finds tissue and samples non-overlapping image patches. CTransPath converts each patch into a vector of 768 features.
2. **Gene-expression channels.** SurvPath groups related genes by biological pathway. A small neural network maps each pathway’s expression values to a token.
3. **Input-dependent weighted sums.** Pathway tokens attend to pathways and image patches. Image patches attend to pathways. The attention layer omits direct patch-to-patch comparisons. With 331 pathways and 4,096 patches, this requires about 2.8 million attention scores per head instead of 19.6 million in a dense matrix.
4. **Discrete-time survival.** The prediction head estimates a conditional event probability, or hazard, for each of four time bins. The survival probability through bin k is the product of the probabilities of surviving each bin up to k.

The course guide explains the signal-processing concepts with equations and worked examples. [Signal processing guide](SIGNAL_PROCESSING_README.md)

## Training the full multimodal model

Full SurvPath needs RNA data and CTransPath patch features for the same cases. Place the feature arrays in the prepared cohort’s `features/` directory using the slide filenames listed in its manifest. Each array has one row per patch and 768 columns. Audit the features before training one fold.

```sh
python -m survpath audit --data experiment-runs/coadread-quick/coadread --features
python -m survpath train --data experiment-runs/coadread-quick/coadread --config configs/paper.json --fold 0 --epochs 1 --output experiment-runs/coadread-multimodal-fold0
```

The paper configuration uses CUDA and fits time bins across the cohort to match the released protocol. For a strictly held-out evaluation, use a copy with `"bin_scope": "training"`. The [slide pipeline](src/survpath/wsi.py) provides tissue sampling and feature extraction. Run `python -m survpath --help` for slide download and extraction commands. [NIH GDC](https://portal.gdc.cancer.gov/) · [CTransPath](https://github.com/Xiyue-Wang/TransPath)

## Data and attribution

The RNA expression tables, pathway definitions, disease-specific survival labels, and patient folds come from the authors’ public release. [Pinned SurvPath release](https://github.com/mahmoodlab/SurvPath/tree/3f73ddd6705ec67d643020c5bb04fb13f9f382cc) · [Source hashes](data_sources.json)

Cite the original work using [CITATION.cff](CITATION.cff).
