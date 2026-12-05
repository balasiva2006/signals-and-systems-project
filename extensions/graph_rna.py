"""Extension 1: pathway-sharing diffusion with a retained residual channel."""
import math
import torch
from torch import nn
from survpath.baselines import survival_output


class PathwayGraphFilter(nn.Module):
    """Implicit weighted gene graph, without constructing a dense G-by-G matrix.

    Each step averages OTHER genes within each pathway, then averages those
    messages over a gene's pathways. Thus shared small pathways receive more
    weight than large ones. Singleton/unassigned genes remain unchanged.
    This is finite-step graph diffusion, not an exact Laplacian inverse.
    """
    def __init__(self, genes, pathways, strength=0.2, steps=1):
        super().__init__()
        if genes < 1 or not math.isfinite(strength) or not 0 <= strength <= 1 or steps < 1:
            raise ValueError("Invalid graph filter settings")
        memberships, pathway_ids, sizes = [], [], []
        for group in pathways:
            group = list(group)
            if not group or len(set(group)) != len(group) or min(group) < 0 or max(group) >= genes:
                raise ValueError("Invalid gene indices")
            if len(group) > 1:
                pathway_ids.extend([len(sizes)] * len(group))
                memberships.extend(group)
                sizes.append(len(group))
        self.genes, self.strength, self.steps = genes, strength, steps
        self.register_buffer("members", torch.tensor(memberships, dtype=torch.long))
        self.register_buffer("groups", torch.tensor(pathway_ids, dtype=torch.long))
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.float32))
        self.register_buffer("degree", torch.bincount(self.members, minlength=genes).float())

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.genes:
            raise ValueError("Expected RNA [batch, genes]")
        smooth = x
        for _ in range(self.steps):
            sums = x.new_zeros((x.shape[0], len(self.sizes)))
            sums.index_add_(1, self.groups, smooth[:, self.members])
            messages = (sums[:, self.groups] - smooth[:, self.members]) / (self.sizes[self.groups] - 1)
            neighbors = torch.zeros_like(x)
            neighbors.index_add_(1, self.members, messages)
            neighbors = neighbors / self.degree.clamp_min(1)
            neighbors = torch.where(self.degree > 0, neighbors, smooth)
            smooth = (1 - self.strength) * smooth + self.strength * neighbors
        return smooth, x - smooth


class GraphRNA(nn.Module):
    def __init__(self, genes, pathways, dim=256, bins=4, dropout=0.1, strength=0.2, steps=1):
        super().__init__()
        self.filter = PathwayGraphFilter(genes, pathways, strength, steps)
        layers = []
        for source, target in ((2 * genes, dim), (dim, dim), (dim, dim)):
            layers.extend([nn.Linear(source, target), nn.ReLU(), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers, nn.Linear(dim, bins))

    def forward(self, expression, histology=None):
        smooth, residual = self.filter(expression)
        return survival_output(self.network(torch.cat((smooth, residual), -1)))
