"""Gated MIL, phenotype-cluster MIL, and Nyström TransMIL components."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class AttentionPool(nn.Module):
    def __init__(self, dim, gated=True):
        super().__init__()
        self.value = nn.Linear(dim, max(1, dim // 2))
        self.gate = nn.Linear(dim, max(1, dim // 2)) if gated else None
        self.score = nn.Linear(max(1, dim // 2), 1, bias=False)

    def forward(self, tokens):
        scores = self.value(tokens).tanh()
        if self.gate is not None:
            scores = scores * self.gate(tokens).sigmoid()
        weights = self.score(scores).softmax(dim=1)
        return (weights * tokens).sum(1)


def inverse_iteration(matrix, steps=6):
    """Polynomial Moore-Penrose iteration, independently expressed in matrix algebra."""
    norm1 = matrix.abs().sum(-2).amax(-1)
    norminf = matrix.abs().sum(-1).amax(-1)
    estimate = matrix.transpose(-1, -2) / (norm1 * norminf).clamp_min(1e-8)[..., None, None]
    identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    for _ in range(steps):
        product = matrix @ estimate
        estimate = 0.25 * estimate @ (13 * identity - product @
                                     (15 * identity - product @ (7 * identity - product)))
    return estimate


class NystromAttention(nn.Module):
    def __init__(self, dim, heads=8, landmarks=64, dropout=0.1):
        super().__init__()
        if dim % heads or landmarks < 1:
            raise ValueError("Nyström dimension must divide heads and landmarks must be positive")
        self.heads, self.landmarks = heads, landmarks
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.local = nn.Conv2d(heads, heads, (33, 1), padding=(16, 0), groups=heads, bias=False)

    def forward(self, tokens):
        batch, count, dim = tokens.shape
        q, k, v = self.qkv(self.norm(tokens)).reshape(batch, count, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        q = q * (dim // self.heads) ** -0.5
        if count <= self.landmarks:
            attended = (q @ k.transpose(-1, -2)).softmax(-1) @ v
        else:
            # Variable-length disjoint groups avoid treating padding as landmarks.
            q_land = torch.stack([part.mean(-2) for part in q.tensor_split(self.landmarks, dim=-2)], -2)
            k_land = torch.stack([part.mean(-2) for part in k.tensor_split(self.landmarks, dim=-2)], -2)
            left = (q @ k_land.transpose(-1, -2)).softmax(-1)
            center = (q_land @ k_land.transpose(-1, -2)).softmax(-1)
            right = (q_land @ k.transpose(-1, -2)).softmax(-1)
            attended = left @ inverse_iteration(center) @ (right @ v)
        attended = attended + self.local(v)
        return tokens + self.output(attended.transpose(1, 2).reshape(batch, count, dim))


class TransMIL(nn.Module):
    def __init__(self, dim, dropout, options):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([NystromAttention(dim, options.get("heads", 8),
                                                    options.get("landmarks", 64), dropout) for _ in range(2)])
        self.spatial = nn.ModuleList([nn.Conv2d(dim, dim, size, padding=size // 2, groups=dim)
                                      for size in (7, 5, 3)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, patches):
        batch, count, dim = patches.shape
        side = math.ceil(math.sqrt(count))
        extra = side * side - count
        if extra:
            patches = torch.cat((patches, patches[:, :extra]), dim=1)
        tokens = self.blocks[0](torch.cat((self.cls.expand(batch, -1, -1), patches), dim=1))
        grid = tokens[:, 1:].transpose(1, 2).reshape(batch, dim, side, side)
        encoded = grid + sum(conv(grid) for conv in self.spatial)
        tokens = torch.cat((tokens[:, :1], encoded.flatten(2).transpose(1, 2)), dim=1)
        return self.norm(self.blocks[1](tokens))[:, 0]


class HistologyEncoder(nn.Module):
    def __init__(self, kind, feature_dim, dim, dropout, options):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(nn.Linear(feature_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.aggregate = TransMIL(dim, dropout, options) if kind == "transmil" else AttentionPool(dim, gated=kind != "amisl")

    def forward(self, bag):
        if self.kind == "amisl":
            features, clusters = bag["features"], bag["clusters"]
            if features.shape[0] != 1:
                raise ValueError("AMISL uses the paper's patient batch size of one")
            projected = self.project(features)
            phenotypes = torch.stack([projected[0, clusters[0] == label].mean(0)
                                      for label in clusters[0].unique(sorted=True)], dim=0)[None]
            return self.aggregate(phenotypes)
        return self.aggregate(self.project(bag))
