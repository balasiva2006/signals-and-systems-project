# CPU demonstrations

Both scripts use synthetic inputs and run without patient data or a GPU. Install the project first, then run these commands from the repository root.

```sh
python -m pip install -e .
python demos/attention_demo.py --output experiment-runs/reproduced-demos/attention
python demos/multimodal_smoke.py --output experiment-runs/reproduced-demos/synthetic-multimodal.json
```

## Attention as a weighted sum

[`attention_demo.py`](attention_demo.py) creates two pathway tokens and three image patch tokens. It uses identity projections so the attention scores can be traced to dot products of the input vectors. Increasing the first component of one patch changes the weight assigned to it by the first pathway from **0.251 to 0.579**. The script compares both weights and output vectors with an independent dense calculation that masks patch-to-patch links.

Open the [saved heatmap](../experiment-runs/demos/attention/attention-weights.png). Rows are queries and columns are keys. Gray cells show interactions the model skips. The [numerical report](../results/demos/attention-demo.json) records the exact values.

## Multimodal training and inference

[`multimodal_smoke.py`](multimodal_smoke.py) generates six synthetic examples containing gene expression and image patch features. The script uses four for five optimizer steps, checks that gradients reach both input branches, then computes four-bin survival curves for the two remaining examples. It checks that the curves are finite and nonincreasing. [Saved report](../results/demos/synthetic-multimodal.json)
