# Signal processing in SurvPath

SurvPath takes two measurements of a tumor. A microscope image describes the
tissue’s spatial structure, and an RNA expression vector describes gene activity.
The full model combines their features and predicts survival across discrete
time intervals. [SurvPath paper](https://arxiv.org/abs/2304.06819)

| Part of the pipeline | Signal-processing concept | Where to look |
| --- | --- | --- |
| Tissue mask | Color-space conversion, median filtering, thresholding, and morphology | [Slide preprocessing](src/survpath/wsi.py) |
| Patch extraction | Spatial windows, sampling resolution, and resampling | [Patch coordinates and extraction](src/survpath/wsi.py) |
| Image and RNA encoding | Learned spatial filters, normalization, and multichannel feature extraction | [Image encoder](src/survpath/encoder.py) · [RNA preprocessing](src/survpath/data.py) |
| Multimodal attention | Similarity scores and input-dependent weighted sums | [SurvPath model](src/survpath/model.py) |
| Patient representation | Mean pooling across tokens | [SurvPath model](src/survpath/model.py) |
| Survival prediction | Time quantization, discrete-time probabilities, and a cumulative product | [Preprocessing](src/survpath/data.py) · [Survival objective](src/survpath/survival.py) |

## 1. Tissue segmentation and spatial sampling

A digital slide is a two-dimensional signal with three color channels,
$I[x,y,c]$, where $x$ and $y$ index pixels and $c$ indexes color. The code
identifies tissue on a lower-resolution thumbnail so it can skip mostly blank
regions when making patches:

1. Convert the thumbnail from RGB to HSV and use its **saturation** channel.
2. Apply a **median filter**, which replaces each value with the median in its
   neighborhood. This nonlinear operation suppresses isolated pixel changes.
3. Use **Otsu thresholding** to pick a cutoff from the intensity histogram and
   make a binary tissue mask.
4. Apply **morphological closing** to fill small gaps in the mask. Keep a patch
   when the estimated tissue coverage meets the configured threshold, 50% by
   default.

The slide already consists of pixel samples. The patching step takes
**non-overlapping spatial windows** from that image. The code uses a target
resolution of 0.5 micrometers per pixel by default. A $256\times256$ patch at
that resolution spans about $128\times128$ micrometers of tissue. If the scanner
recorded the slide at 0.25 micrometers per pixel, the same physical window spans
512 native pixels along each side. Choosing a slide pyramid level and resizing
the window brings patches from different scans to a common scale.

Two operations have different purposes here. **Patch extraction** determines
which tissue windows are available. **Training-time patch subsampling** caps the
number of available patches fed to the model for a patient, at 4,096 by default
in the paper configuration. Evaluation uses the available patches. [Slide pipeline](src/survpath/wsi.py) · [Patient input preparation](src/survpath/data.py)

## 2. Feature extraction from images and RNA

**Histology.** The transform resizes a patch to $224\times224$ and normalizes
its color channels for CTransPath. The encoder starts with learned
$3\times3$ spatial kernels. Its two stride-2 convolution layers reduce spatial
resolution while extracting feature maps. Each output patch embedding contains
768 values. A learned projection maps that embedding into the token space used
by SurvPath. The encoder combines convolution with nonlinear operations and
transformer layers. [Encoder](src/survpath/encoder.py) · [Model](src/survpath/model.py)

**RNA.** Each patient has a vector of 4,999 released gene-expression
measurements. Treat these as **measurement channels**. The full model gathers
related channels into 331 biological pathways. Each pathway has a small neural
network that converts its selected channels to a token. Some genes belong to
several pathways and can contribute to several tokens. The completed CPU
baseline uses the expression vector directly in an MLP. Its global min-max
scaling is fitted on the training fold and applied to both training and
validation patients. [RNA preprocessing](src/survpath/data.py) · [Pathway tokenizer](src/survpath/model.py) · [RNA-only baseline](src/survpath/baselines/omics.py)

## 3. Attention is an input-dependent weighted sum

Each token is projected into a **query** $q_i$, **key** $k_j$, and **value**
$v_j$. A query is compared with each allowed key using the scaled dot product
$s_{ij}=q_i^\top k_j/\sqrt{d}$, where $d$ is the head dimension. The
softmax turns those scores into weights that sum to 1 for each valid query.
The layer returns the weighted sum of the values:

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{\ell\in A_i}\exp(s_{i\ell})},
\qquad z_i=\sum_{j\in A_i}a_{ij}v_j.
$$

Here $A_i$ is the set of keys the query can use. The weighted sum is linear in
the values **when the weights are fixed**. In attention, the input determines
the weights as well as the values, so the complete operation is nonlinear.
This gives a direct Signals and Systems connection to the superposition
principle. [Attention implementation](src/survpath/model.py)

| Query | Pathway keys | Histology patch keys |
| --- | --- | --- |
| Pathway | Included | Included |
| Histology patch | Included | Skipped |

With $P$ pathways and $H$ patches, the three retained blocks have
$P^2+2PH$ scores per head. Dense attention would have $(P+H)^2$ scores.
For $P=331$ and $H=4{,}096$, the counts are **2,821,113** and
**19,598,329** respectively, a factor of **6.95**. With a fixed number of
pathways, the retained count grows linearly with the number of patches.

### What the demo shows

In the synthetic example, changing the second patch token from $(1,1)$ to
$(3,1)$ increases the weight given to it by the first pathway from **0.251 to
0.579**. The attention weights and resulting vectors match an independent
dense calculation that masks the skipped entries. In the heatmap, rows are
queries, columns are keys, and gray cells show the skipped block. [Demo script](demos/attention_demo.py) · [Heatmap](experiment-runs/demos/attention/attention-weights.png) · [Exact measurements](results/demos/attention-demo.json)

## 4. Pooling turns tokens into a patient representation

After attention and a feed-forward layer, the model averages pathway features
and patch features separately. A mean is a weighted sum with equal weights.
The two averages are concatenated and passed to the survival head. In the
fusion model, patch tokens are treated as a set, so changing their order
preserves the pooled prediction at inference. Patch coordinates are stored
separately so patch scores can be placed back on the slide for interpretation.
[Pooling](src/survpath/model.py) · [Slide coordinates and overlays](src/survpath/wsi.py)

## 5. Discrete-time survival and censoring

The COADREAD outcome records contain follow-up or event times in months. The
completed CPU experiment uses event-time quantiles from each training fold to
divide time into four intervals. This is **time quantization**. Quantile
intervals can have different durations.

The model applies a sigmoid to each output to obtain a **hazard** $h[k]$, the
conditional probability of the disease-specific event in interval $k$ given
survival to the start of that interval. Numbering the intervals from 1, the
survival sequence is

$$
S[0]=1,\qquad S[k]=(1-h[k])S[k-1]=\prod_{i=1}^{k}(1-h[i]).
$$

For hazards of **10%** and **20%**, survival through the first interval is
**90%** and survival through both is **72%**, since $0.90\times0.80=0.72$.
The product makes the survival sequence nonincreasing. The model ranks
patients using a risk score equal to the negative sum of the four survival
probabilities.

An observed event in bin $k$ contributes likelihood $S[k-1]h[k]$.
A right-censored record contributes the likelihood of remaining event-free
through its recorded bin. The code accumulates log survival terms to compute
the negative log-likelihood used in training. [Time bins](src/survpath/data.py) · [Prediction head](src/survpath/model.py) · [Censor-aware loss](src/survpath/survival.py)

## What the project verified

- **Real RNA and survival labels.** The RNA-only baseline uses normalization,
  discrete-time survival modeling, and censor-aware training. Its mean
  held-out C-index across the five COADREAD folds was **0.669**. [Results](results/README.md)
- **Synthetic multimodal inputs.** The attention demo checks adaptive weights.
  A separate CPU run trained both SurvPath branches on synthetic features and
  checked survival curves on two held-out synthetic examples. [Demo guide](demos/README.md)

The full slide processing pipeline and its connection to the model are
implemented. Measuring full SurvPath performance on real patients requires
matching slide features and RNA for those patients.
