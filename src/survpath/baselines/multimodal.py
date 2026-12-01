"""Late fusion and genomic-guided attention/optimal-transport fusion."""
import math
import torch
from torch import nn
from ..model import PathwayTokenizer
from .histology import AttentionPool


class Fusion(nn.Module):
    def __init__(self, dim, kind, dropout, width=32):
        super().__init__()
        self.kind = kind
        if kind == "kp":
            self.left, self.right = nn.Linear(dim, width), nn.Linear(dim, width)
            self.left_gate, self.right_gate = nn.Linear(2 * dim, width), nn.Linear(2 * dim, width)
            inputs = (width + 1) ** 2
        else:
            inputs = 2 * dim
        self.project = nn.Sequential(nn.Linear(inputs, dim), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(dim, dim), nn.ReLU())

    def forward(self, histology, omics):
        joined = torch.cat((histology, omics), dim=-1)
        if self.kind == "kp":
            left = self.left(histology).relu() * self.left_gate(joined).sigmoid()
            right = self.right(omics).relu() * self.right_gate(joined).sigmoid()
            one = left.new_ones(left.shape[0], 1)
            left, right = torch.cat((left, one), -1), torch.cat((right, one), -1)
            joined = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(1)
        return self.project(joined)


@torch.no_grad()
def unbalanced_transport(patches, pathways, entropy=0.1, relaxation=0.5, iterations=100):
    """Log-domain generalized Sinkhorn with uniform reference marginals.

    The transport solve is held fixed during each network update (MOTCat Algorithm 1).
    Return raw mass, not row-normalized attention: the unbalanced mass is meaningful.
    """
    if entropy <= 0 or relaxation <= 0 or iterations < 1:
        raise ValueError("OT entropy, marginal relaxation, and iterations must be positive")
    cost = torch.cdist(patches.float(), pathways.float()).square()
    cost = cost / cost.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    kernel = -cost / entropy
    rows, columns = cost.shape[-2:]
    u, v = cost.new_zeros(cost.shape[:-1]), cost.new_zeros((*cost.shape[:-2], columns))
    exponent = relaxation / (relaxation + entropy)
    for _ in range(iterations):
        u = exponent * (-math.log(rows) - torch.logsumexp(kernel + v.unsqueeze(-2), dim=-1))
        v = exponent * (-math.log(columns) - torch.logsumexp(kernel + u.unsqueeze(-1), dim=-2))
    return (kernel + u.unsqueeze(-1) + v.unsqueeze(-2)).exp().to(patches.dtype)


class CoAttention(nn.Module):
    def __init__(self, pathways, feature_dim, dim, dropout, transport, options):
        super().__init__()
        self.transport, self.options = transport, options
        self.tokenizer = PathwayTokenizer(pathways, dim, dropout)
        self.project = nn.Sequential(nn.Linear(feature_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.cross = None if transport else nn.MultiheadAttention(dim, 1, dropout=dropout, batch_first=True)
        def transformer():
            return nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, options.get("heads", 8),
                                          dim * 2, dropout=dropout, batch_first=True), 2,
                                          enable_nested_tensor=False)
        self.path_transformer, self.omic_transformer = transformer(), transformer()
        self.path_pool, self.omic_pool = AttentionPool(dim), AttentionPool(dim)
        self.path_rho, self.omic_rho = nn.Sequential(nn.Linear(dim, dim), nn.ReLU()), nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.fusion = Fusion(dim, "cat", dropout)

    def forward(self, expression, histology):
        omics, patches = self.tokenizer(expression), self.project(histology)
        if self.transport:
            plan = unbalanced_transport(patches, omics, self.options.get("ot_entropy", 0.1),
                                        self.options.get("ot_relaxation", 0.5), self.options.get("ot_iterations", 100))
            selected = plan.transpose(-1, -2) @ patches
        else:
            selected, _ = self.cross(omics, patches, patches, need_weights=False)
        path = self.path_rho(self.path_pool(self.path_transformer(selected)))
        omic = self.omic_rho(self.omic_pool(self.omic_transformer(omics)))
        return self.fusion(path, omic)
