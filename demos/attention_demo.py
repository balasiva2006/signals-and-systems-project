"""Demonstrate SurvPath attention on two synthetic pathway and three patch tokens."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from survpath.model import MultimodalAttention


@torch.inference_mode()
def demonstrate(output):
    pathways = torch.tensor([[[1., 0.], [0., 1.]]])
    patches = torch.tensor([[[1., 0.], [1., 1.], [0., 1.]]])
    changed_patches = patches.clone()
    changed_patches[0, 1, 0] += 2
    attention = MultimodalAttention(dim=2).eval()
    # Identity Q, K and V make every score traceable to a token dot product.
    attention.qkv.weight.copy_(torch.eye(2).repeat(3, 1))
    measurements = []
    matrices = []
    for inputs in (patches, changed_patches):
        pathway_result, patch_result, blocks = attention(pathways, inputs, return_attention=True)
        top = torch.cat((blocks["pathway_to_pathway"], blocks["pathway_to_histology"]), dim=-1)
        bottom = torch.cat((blocks["histology_to_pathway"], torch.zeros(1, 3, 3)), dim=-1)
        weights = torch.cat((top, bottom), dim=1)

        values = torch.cat((pathways, inputs), dim=1)
        scores = (values @ values.transpose(-1, -2)) / (values.shape[-1] ** 0.5)
        scores[:, 2:, 2:] = -torch.inf
        dense_weights = scores.softmax(dim=-1)
        torch.testing.assert_close(weights, dense_weights)
        torch.testing.assert_close(torch.cat((pathway_result, patch_result), dim=1), dense_weights @ values)
        matrices.append(weights[0].numpy())
        measurements.append({"patch_2_weight_for_pathway_1": weights[0, 0, 3].item(),
                             "pathway_1_output": pathway_result[0, 0].tolist()})

    labels = ["Pathway 1", "Pathway 2", "Patch 1", "Patch 2", "Patch 3"]
    permitted = np.ones((5, 5), dtype=bool)
    permitted[2:, 2:] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), layout="constrained", sharey=True)
    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="#e4e7ec")
    for axis, matrix, title in zip(axes, matrices, ("Original tokens", "Patch 2 first component increases by 2")):
        chart = axis.imshow(np.ma.masked_where(~permitted, matrix), cmap=cmap, vmin=0, vmax=1)
        axis.set_xticks(range(5), labels, rotation=35, ha="right")
        axis.set_yticks(range(5), labels)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Key token")
        for (row, col), value in np.ndenumerate(matrix):
            if permitted[row, col]:
                axis.text(col, row, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > .55 else "#132238")
    axes[0].set_ylabel("Query token")
    fig.suptitle("SurvPath attention on synthetic tokens\nGray cells are excluded from attention", fontsize=15)
    fig.colorbar(chart, ax=axes, label="Attention weight", shrink=.75)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "attention-weights.png", dpi=160, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)

    pathways_count, patch_count = 331, 4096
    full = (pathways_count + patch_count) ** 2
    blocked = pathways_count ** 2 + 2 * pathways_count * patch_count
    report = {"inputs": "synthetic tokens with identity Q, K and V projections",
              "dense_masked_reference_matches": True, "original": measurements[0],
              "patch_2_changed": measurements[1],
              "score_entries": {"pathways": pathways_count, "patches": patch_count,
                                "dense": full, "survpath": blocked, "dense_to_survpath_ratio": full / blocked}}
    (output / "attention-demo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiment-runs/demos/attention"))
    print(json.dumps(demonstrate(parser.parse_args().output), indent=2))
