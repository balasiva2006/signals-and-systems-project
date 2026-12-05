# SurvPath for Signals and Systems

SurvPath predicts cancer-related survival by combining two measurements of a tumor: gene expression and microscope images of tissue. This course project implements the published model in PyTorch and demonstrates how spatial sampling, input-dependent weighted sums, and discrete time appear in its prediction pipeline. [Jaume et al., CVPR 2024](https://arxiv.org/abs/2304.06819)

## What we ran

| Experiment | Data and scope | Result |
| --- | --- | --- |
| Quick RNA-only run | Real TCGA COADREAD gene expression. One CPU epoch on fold 0, with 238 training patients and 58 held-out patients. | **0.691 validation C-index** |
| Five-fold RNA-only run | Real TCGA COADREAD gene expression. Five CPU epochs per fold across 296 patients. | **0.669 mean validation C-index**, with a fold standard deviation of **0.097** |
| SurvPath demonstrations | Synthetic pathway and patch tokens for attention, plus synthetic RNA, image features, and labels for training. | Block attention matched a dense masked calculation. Five optimizer steps and inference completed. |

We imported 4,999 gene measurements per retained COADREAD case from the authors’ release and verified that each patient was held out exactly once. The models were evaluated at the final epoch using the released folds. A C-index of 0.669 means the risk scores correctly ordered about 67% of comparable patient pairs on average across folds, with tied scores receiving half credit. The study used held-out patients from the same cohort and had no independent test cohort. [Detailed results](results/README.md)

COADREAD alone has about 208 GB of raw microscope slides in the project’s download manifest. Processing them requires computing features for each tissue patch. We used the release’s RNA tables for the real-data experiment and exercised the full architecture with synthetic inputs. Full SurvPath training and evaluation on matched real slides and RNA remain outside the completed experiments.

## Measured results

### RNA-only validation on real COADREAD patients

| Run | Epochs | Training patients | Validation patients | Validation C-index |
| --- | ---: | ---: | ---: | ---: |
| Quick run, fold 0 | 1 | 238 | 58 | 0.691 |
| Five-fold run, fold 0 | 5 | 238 | 58 | 0.837 |
| Five-fold run, fold 1 | 5 | 225 | 71 | 0.573 |
| Five-fold run, fold 2 | 5 | 251 | 45 | 0.577 |
| Five-fold run, fold 3 | 5 | 229 | 67 | 0.669 |
| Five-fold run, fold 4 | 5 | 241 | 55 | 0.691 |

The five-fold mean is **0.669**, with a **standard deviation of 0.097** across folds. [Quick-run metrics](results/validation/coadread-quick.json) · [Five-fold metrics](results/validation/coadread-cross-validation.json)

### Synthetic SurvPath demonstrations

- **Attention.** Changing one patch token increased the weight assigned to it by the first pathway from **0.251 to 0.579**. The computed weights and outputs matched the dense masked reference. [Heatmap](experiment-runs/demos/attention/attention-weights.png) · [Numerical report](results/demos/attention-demo.json)
- **Multimodal training.** The loss went from **1.717 to 1.419** over five CPU optimizer steps on four synthetic examples. Both input branches received gradients. The model then produced finite, nonincreasing survival curves for two held-out synthetic examples. [Training report](results/demos/synthetic-multimodal.json)

## How the full model works

1. **Spatial sampling.** The slide pipeline finds tissue and samples non-overlapping image patches. CTransPath converts each patch into a vector of 768 features.
2. **Gene-expression channels.** SurvPath groups related genes by biological pathway. A small neural network maps each pathway’s expression values to a token.
3. **Input-dependent weighted sums.** Pathway tokens attend to pathways and image patches. Image patches attend to pathways. The attention layer omits direct patch-to-patch comparisons. With 331 pathways and 4,096 patches, this requires about 2.8 million attention scores per head instead of 19.6 million in a dense matrix.
4. **Discrete-time survival.** The prediction head estimates a conditional event probability, or hazard, for each of four time bins. The survival probability through bin k is the product of the probabilities of surviving each bin up to k.

The [attention demo](demos/README.md) shows what an input-dependent weighted sum looks like numerically. The [model implementation](src/survpath/model.py) contains the complete multimodal path.

The [Signal Processing README](SIGNAL_PROCESSING_README.md) explains the course concepts in detail, with equations, code links, and worked examples.

## Run the project

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install -e .
python run_project.py --quick --output experiment-runs/reproduced-quick
python demos/attention_demo.py --output experiment-runs/reproduced-demos/attention
python demos/multimodal_smoke.py --output experiment-runs/reproduced-demos/synthetic-multimodal.json
```

The quick runner downloads about 12 MB of CSV files from the authors’ pinned GitHub commit and verifies their SHA-256 hashes. The `--output` arguments use fresh paths so the saved runs and demos can still be inspected. For all five folds, run:

```sh
python run_project.py --output experiment-runs/reproduced-five-fold
```

For an offline run, add `--release-dir PATH` with an exact copy of the CSV files in the [source manifest](data_sources.json). You can also train directly from the repository’s prepared COADREAD data without downloading the original CSVs:

```sh
python -m survpath train --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --fold 0 --epochs 1 --output experiment-runs/reproduced-from-prepared-data
```

## Where to look

| Location | Contents |
| --- | --- |
| [`src/survpath/`](src/survpath/) | Model, training, data processing, inference, and interpretation |
| [`configs/`](configs/) | CPU baseline and full-model settings |
| [`demos/`](demos/README.md) | Runnable attention and synthetic multimodal examples |
| [`experiment-runs/`](experiment-runs/README.md) | Prepared data, fold assignments, predictions, metrics, and plots |
| [`results/`](results/README.md) | Summary scores and demonstration reports |

The [SurvPath model](src/survpath/model.py), [comparison models](src/survpath/baselines/), [training engine](src/survpath/engine.py), [survival loss and metrics](src/survpath/survival.py), [slide pipeline](src/survpath/wsi.py), and [CTransPath adapter](src/survpath/encoder.py) live in the source package. Git includes the generated reports, plots, case-level predictions, and prepared data. The [.gitignore](.gitignore) excludes `*.pt` checkpoints, which are created locally by training.

## Training the full multimodal model

Full SurvPath needs RNA data and CTransPath patch features for the same cases. Place the feature arrays in the prepared cohort’s `features/` directory using the slide filenames listed in its manifest. Each array has one row per patch and 768 columns. Audit the features before training one fold.

```sh
python -m survpath audit --data experiment-runs/coadread-quick/coadread --features
python -m survpath train --data experiment-runs/coadread-quick/coadread --config configs/paper.json --fold 0 --epochs 1 --output experiment-runs/coadread-multimodal-fold0
```

The paper configuration uses CUDA and fits time bins across the cohort to match the released protocol. For a strictly held-out evaluation, use a copy with `"bin_scope": "training"`. The [slide pipeline](src/survpath/wsi.py) provides tissue sampling and feature extraction. Run `python -m survpath --help` for slide download and extraction commands. [NIH GDC](https://portal.gdc.cancer.gov/) · [CTransPath](https://github.com/Xiyue-Wang/TransPath)

## Data and attribution

The RNA expression tables, pathway definitions, disease-specific survival labels, and patient folds come from the authors’ public release. [Pinned SurvPath release](https://github.com/mahmoodlab/SurvPath/tree/3f73ddd6705ec67d643020c5bb04fb13f9f382cc) · [Source hashes](data_sources.json)

This course implementation was developed with AI assistance. Cite the original work using [CITATION.cff](CITATION.cff).

## Graph RNA experiment

The independent graph RNA extension smooths expression through shared pathway
membership, retains the residual, and trains a survival MLP on both channels.
It uses the prepared RNA data without image features. Run from the repository root:

```sh
python -m pip install -e .
python -m extensions.train --extension graph --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --epochs 5 --fold 0 --output experiment-runs/ext-graph-fold0
```

Use a fresh output directory. For the control, select `--extension rna-baseline`
with identical settings and a separate output directory. Repeat folds 0 through 4
for a five-fold comparison; preprocessing is fitted on training patients only.
The runner loads modules only for the selected experiment, so graph RNA can run
before the noise-aware and spatial extensions are merged.

No graph RNA results are included yet, and no improvement over the baseline has
been established. Completed runs produce `settings.json`, `history.json`,
`metrics.json`, and `predictions.csv` for sharing; `extension.pt` stays local.
See [extension details](extensions/README.md) for method and evaluation limitations.
