# SurvPath for Signals and Systems

A PyTorch course project on cancer survival prediction using gene expression and tissue images, with three experimental extensions: **Graph RNA**, **Noise-aware training**, and **Spatial-aware modeling**.

The project implements the architecture from [Jaume et al., CVPR 2024](https://arxiv.org/abs/2304.06819), connects it to Signals and Systems concepts, and evaluates Graph RNA on real TCGA COADREAD patients. It also includes RNA baseline runs, synthetic multimodal checks, and reported Noise-aware and Spatial-aware result tables.

**Start here:** [Project presentation](Project_Presentation.pdf) · [Signals and Systems explanation](SIGNAL_PROCESSING_README.md) · [Graph RNA results](experiment-runs/graph-rna/README.md) · [Noise/spatial results](results/noise_spatial_results/README.md)

## Our contribution

| Component | What we implemented |
| --- | --- |
| SurvPath | Pathway encoders, tissue-feature projection, block attention, and discrete-time survival prediction |
| Graph RNA | Pathway graph diffusion with a retained residual channel and an RNA survival MLP |
| Noise-aware training | Clean and perturbed input views with survival loss and hazard consistency |
| Spatial-aware modeling | Same-slide patch neighborhoods and a learned residual feature update |
| Evaluation | RNA baselines, five-fold Graph RNA validation, and synthetic attention and training checks |

The extensions build on the published model. They are experimental methods, and the available results do not establish improvements over the original paper under a matched evaluation protocol.

## Results and evidence

### Three experimental extensions

| Experiment | Five-fold mean C-index ± SD | Available evidence |
| --- | ---: | --- |
| **Graph RNA** | **0.6706 ± 0.1027** | Real COADREAD validation. Patient predictions, final metrics, and training histories are archived and internally checked. |
| Noise-aware | 0.6850 ± 0.0221 | Supplied summary tables and fold scores. Patient predictions, training logs, and cohort details are not included in that results package. |
| Spatial-aware | 0.6950 ± 0.0255 | Supplied summary tables and fold scores. Patient predictions, training logs, and cohort details are not included in that results package. |

The team-result standard deviations use the population convention (`ddof=0`). **These rows do not form a controlled ranking:** the Noise-aware and Spatial-aware summaries do not establish that they used the same cohort and protocol as Graph RNA. Their source labels them as evaluated results; importing the tables does not independently verify the underlying experiments.

For Graph RNA, all **296 patients** appear in validation exactly once across the five released folds. C-index and mean negative log-likelihood were recomputed from the prediction CSVs and matched the saved metrics. Validation IDs matched the source splits and were disjoint from training IDs. These checks verify the saved outputs; training was not rerun during integration. There is **no independent test cohort**.

- [Graph RNA fold scores and aggregate summary](experiment-runs/graph-rna/)
- [Noise-aware and Spatial-aware comparison tables](results/noise_spatial_results/tables/overall_comparison.csv)
- [Reported noise-robustness scores](results/noise_spatial_results/tables/noise_robustness.csv)

### Supporting baseline and implementation checks

| Run | Scope | Result |
| --- | --- | --- |
| Quick RNA baseline | Real COADREAD, fold 0, one CPU epoch | 0.691 validation C-index |
| Five-fold RNA baseline | Real COADREAD, five CPU epochs per fold | 0.669 ± 0.097 validation C-index |
| Attention demonstration | Synthetic pathway and patch tokens | Block attention matches a dense masked reference |
| Multimodal training demonstration | Four synthetic training examples, five CPU optimizer steps | Loss decreases from 1.717 to 1.419; both branches receive gradients |

The earlier RNA baseline and Graph RNA are separate runs. Keep their scores and settings separate when comparing them. See the [baseline results](results/README.md) and [synthetic demonstration reports](results/demos/).

C-index measures how often predicted risks correctly order comparable patients by survival outcome, with tied risks receiving half credit. Higher values indicate better ranking. It does not measure classification accuracy or identify biological causes.

## How SurvPath works

1. **Tissue sampling:** find tissue in whole-slide images and extract non-overlapping patches. Frozen CTransPath maps each patch to 768 features, followed by projection to the token dimension.
2. **Pathway tokenization:** group gene-expression measurements into biological pathways. Independent neural encoders produce 331 pathway tokens in the paper configuration.
3. **Cross-modal attention:** pathways attend to pathways and image patches; image patches attend to pathways. Direct patch-to-patch attention is omitted.
4. **Survival prediction:** pool each modality, concatenate the summaries, and predict four conditional event probabilities, or hazards. Survival through a time bin is the product of the probabilities of surviving each bin up to that point.

With 331 pathways and 4,096 patches, the retained attention blocks require **2,821,113 scores per head**, compared with **19,598,329** for full attention, about **6.95 times fewer score entries**. This compares attention-score counts, rather than measured runtime.

[Model implementation](src/survpath/model.py) · [Survival loss and metrics](src/survpath/survival.py) · [Attention demonstration](demos/README.md)

## The three extensions

### 1. Graph RNA

The [graph filter](extensions/graph_rna.py) averages other genes within each pathway, then averages those pathway messages for each gene. One diffusion step with strength 0.2 combines the original expression with its neighbor signal. The model concatenates the smoothed expression and the residual, then feeds them to an MLP with three hidden layers and four survival outputs.

The residual retains gene-specific differences removed by smoothing. Singleton and unassigned genes remain unchanged. The graph uses pathway membership, without patient outcomes entering graph construction. Because concatenation increases the first-layer parameter count, a capacity-matched baseline is needed to isolate the effect of graph filtering.

The archived run used 4,999 genes, hidden dimension 256, CUDA, seed 1, and five epochs per fold. Scaling and survival time bins were fitted on training patients only. Validation uses the final epoch.

### 2. Noise-aware training

The [noise-aware extension](extensions/noise_aware.py) averages survival loss over clean and perturbed input views and adds a hazard-consistency penalty. Perturbations include Gaussian RNA noise, Gaussian image-feature noise, and patch masking that always retains at least one patch.

The repository includes [reported perturbation summaries](results/noise_spatial_results/tables/noise_robustness.csv). The shared training runner evaluates clean validation inputs; it does not itself reproduce that separate robustness benchmark. Establishing robustness gains requires identical held-out perturbations and controls.

### 3. Spatial-aware modeling

The [spatial extension](extensions/spatial_filter.py) finds bounded nearest neighbors within the same slide. It combines a patch's original features, its neighbor average, and their difference through a learned residual projection. Isolated patches use their own features as the neighbor average. Zero initialization preserves a loaded base model before fine-tuning.

Spatial training requires patch coordinates aligned row-for-row with the image features. Neighborhoods never connect patches from different slides. The radius is measured in level-zero pixels.

## Signals and Systems connections

| Course concept | Connection to the project |
| --- | --- |
| Spatial sampling | Tissue windows at a defined resolution become discrete patch inputs |
| Signal representation | Gene-expression channels and patch embeddings represent complementary measurements |
| Graph filtering | Graph RNA smooths expression over pathway-defined neighborhoods and retains a residual |
| Noise and perturbations | Noise-aware training examines sensitivity to corrupted features and missing patches |
| Local spatial aggregation | Spatial-aware modeling combines a patch with nearby tissue features |
| Weighted sums | Attention aggregates values with weights that depend on the input |
| Discrete time | Conditional hazards define survival across four time bins |

Gene channels are categorical measurements, not samples of a temporal waveform. Neural encoders and attention are input-dependent transformations; they should not be described as linear time-invariant systems. See the [detailed course explanation](SIGNAL_PROCESSING_README.md).

## Run the project

Use **Python 3.10 or later**. Run commands from the repository root so the `extensions` package is available.

### Install and run the baseline

```sh
python -m pip install -e .
python run_project.py --quick --output experiment-runs/reproduced-quick
```

The quick runner downloads about 12 MB of CSV files from the authors' pinned release and verifies their SHA-256 hashes. For all five baseline folds:

```sh
python run_project.py --output experiment-runs/reproduced-five-fold
```

For offline use, add `--release-dir PATH` pointing to the exact CSV files listed in [data_sources.json](data_sources.json). The prepared COADREAD data already in the repository can also be used directly:

```sh
python -m survpath train --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --fold 0 --epochs 1 --output experiment-runs/reproduced-from-prepared-data
```

### Run Graph RNA

```sh
python -m extensions.train --extension graph --data experiment-runs/coadread-quick/coadread --config configs/cpu-rna.json --device cuda --seed 1 --strength 0.2 --steps 1 --epochs 5 --fold 0 --output experiment-runs/reproduced-graph-fold0
```

Use `--device cpu` if CUDA is unavailable. Repeat with `--fold 1` through `--fold 4`, using a fresh output directory for each fold. A CPU run may differ numerically from the archived CUDA run. The extension runner records settings, histories, metrics, predictions, and a checkpoint; it does not support resuming an interrupted run.

### Run demonstrations and extension checks

```sh
python demos/attention_demo.py --output experiment-runs/reproduced-demos/attention
python demos/multimodal_smoke.py --output experiment-runs/reproduced-demos/synthetic-multimodal.json
python -m unittest extensions.test_extensions -v
```

See the [extension instructions](extensions/README.md) for Noise-aware and Spatial-aware commands. Both require matched real image-feature arrays, which are absent from the prepared RNA cohort. Spatial-aware training additionally requires aligned coordinates. The supplied summary tables do not replace those inputs or provide a complete reproduction of the reported runs.

### Prepare full multimodal inputs

Place CTransPath feature arrays under the prepared cohort's `features/` directory, using the slide filenames in its manifest. Each array must have one row per patch and 768 columns. Audit the inputs before training:

```sh
python -m survpath audit --data experiment-runs/coadread-quick/coadread --features
```

The [slide pipeline](src/survpath/wsi.py) supports tissue sampling and feature extraction. For the original training engine, use a copy of [configs/paper.json](configs/paper.json) with `"bin_scope": "training"` for training-only time-bin fitting. The extension runner enforces training-only fitting independently of that configuration field. Run `python -m survpath --help` for available commands.

## Repository guide

| Location | Contents |
| --- | --- |
| [Project_Presentation.pdf](Project_Presentation.pdf) | Project presentation |
| [src/survpath/](src/survpath/) | Core models, training, inference, preprocessing, and interpretation |
| [extensions/](extensions/) | Graph RNA, Noise-aware, Spatial-aware, and the independent training runner |
| [configs/](configs/) | CPU baseline and full-model configurations |
| [experiment-runs/graph-rna/](experiment-runs/graph-rna/) | Graph RNA patient predictions, histories, and validation metrics |
| [results/noise_spatial_results/](results/noise_spatial_results/) | Reported Noise-aware and Spatial-aware summary tables |
| [experiment-runs/](experiment-runs/README.md) | Prepared data and archived baseline/demo outputs |
| [results/](results/README.md) | Earlier baseline summaries and synthetic checks |
| [demos/](demos/README.md) | Runnable attention and multimodal demonstrations |

The [.gitignore](.gitignore) excludes `*.pt` model checkpoints. Preserve archived result folders and use fresh output paths for new runs.

## Limitations and next steps

- Graph RNA validation covers one cohort, with substantial variation across folds and no independent test cohort.
- Noise-aware and Spatial-aware tables need supporting patient predictions, splits, run settings, and training logs before independent verification or matched comparisons.
- Full SurvPath training on matched real slides and RNA is not demonstrated by the repository's synthetic multimodal checks.
- C-index and perturbation scores do not establish biological explanations. Gene/pathway attributions and tissue-region maps need separate analysis and validation.
- Controlled comparisons should use matching splits, preprocessing, training budgets, and appropriate model-capacity controls. Select hyperparameters using training-only inner validation.

## Team, data, and attribution

**Team:** P Bala Siva, A Sreeja, and K Reshmitha.

The RNA measurements, pathway definitions, disease-specific survival labels, and patient folds come from the authors' public release. [Pinned SurvPath release](https://github.com/mahmoodlab/SurvPath/tree/3f73ddd6705ec67d643020c5bb04fb13f9f382cc) · [Source manifest and hashes](data_sources.json)

This is a course implementation developed with AI assistance. Credit the original method using [CITATION.cff](CITATION.cff). [Original paper](https://arxiv.org/abs/2304.06819) · [NIH GDC](https://portal.gdc.cancer.gov/) · [CTransPath](https://github.com/Xiyue-Wang/TransPath)
