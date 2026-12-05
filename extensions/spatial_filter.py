"""Extension 6: same-slide bounded spatial neighborhoods on cached features."""
import math
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from survpath.model import SurvPath


def spatial_neighbors(coordinates, slide_ids, k=8, radius=512.0):
    """Return [H,k] indices, -1 for absent neighbors; exclude each patch itself.

    Coordinates and radius use level-zero slide pixels. A distance limit avoids
    bridging distant tissue. No dense patch-by-patch distance matrix is built.
    """
    xy, slides = np.asarray(coordinates), np.asarray(slide_ids)
    if xy.ndim != 2 or xy.shape[1] != 2 or slides.shape != (len(xy),) or not np.isfinite(xy).all():
        raise ValueError("Expected finite coordinates [H,2] and slide IDs [H]")
    if k < 1 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid neighborhood settings")
    result = np.full((len(xy), k), -1, dtype=np.int64)
    for slide in np.unique(slides):
        rows = np.flatnonzero(slides == slide)
        count = len(rows)
        if count < 2:
            continue
        distances, local = cKDTree(xy[rows]).query(xy[rows], k=min(k + 1, count), distance_upper_bound=radius)
        for position, row in enumerate(rows):
            valid = (local[position] < count) & (local[position] != position) & np.isfinite(distances[position])
            selected = rows[local[position][valid]][:k]
            result[row, :len(selected)] = selected
    return result


class SpatialSurvPath(SurvPath):
    """Original + neighboring mean + contrast, projected as a residual update.

    Zero initialization exactly preserves base-model behavior when weights are
    loaded from an existing SurvPath checkpoint. Requires subsequent training.
    """
    def __init__(self, pathways, **kwargs):
        super().__init__(pathways, **kwargs)
        width = kwargs.get("feature_dim", 768)
        self.spatial_update = nn.Linear(3 * width, width, bias=False)
        nn.init.zeros_(self.spatial_update.weight)

    def filter_features(self, histology, neighbors):
        if histology.shape[0] != 1:
            raise ValueError("Spatial extension uses one patient per batch")
        neighbors = torch.as_tensor(neighbors, dtype=torch.long, device=histology.device)
        h = histology[0]
        if neighbors.ndim != 2 or neighbors.shape[0] != len(h) or (neighbors < -1).any() or (neighbors >= len(h)).any():
            raise ValueError("Neighbors must index the supplied patch bag")
        valid = neighbors >= 0
        summed = (h[neighbors.clamp_min(0)] * valid[..., None]).sum(1)
        mean = summed / valid.sum(1, keepdim=True).clamp_min(1)
        mean = torch.where(valid.any(1, keepdim=True), mean, h)
        joined = torch.cat((h, mean, h - mean), -1)
        return (h + self.spatial_update(joined))[None]

    def forward(self, expression, histology, neighbors=None, return_attention=False):
        if neighbors is None:
            raise ValueError("Provide spatial neighbors aligned with this patch bag")
        return super().forward(expression, self.filter_features(histology, neighbors), return_attention=return_attention)
