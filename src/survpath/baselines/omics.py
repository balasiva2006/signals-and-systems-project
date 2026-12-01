"""Dense, self-normalizing, and pathway-sparse expression encoders."""
import math
from torch import nn
from ..model import PathwayTokenizer


class OmicsEncoder(nn.Module):
    def __init__(self, kind, pathways, genes, dim, dropout, pathway_width):
        super().__init__()
        self.pathways = None
        if kind == "smlp":
            self.pathways = PathwayTokenizer(pathways, pathway_width, dropout)
            self.network = nn.Sequential(nn.Linear(len(pathways) * pathway_width, dim),
                                         nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.ReLU())
        else:
            # Three hidden linear layers plus the shared survival head = four-layer MLP.
            layers = []
            for source, target in ((genes, dim), (dim, dim), (dim, dim)):
                linear = nn.Linear(source, target)
                if kind == "snn":
                    nn.init.normal_(linear.weight, std=1 / math.sqrt(source))
                    nn.init.zeros_(linear.bias)
                layers.extend([linear, nn.SELU() if kind == "snn" else nn.ReLU(),
                               nn.AlphaDropout(dropout) if kind == "snn" else nn.Dropout(dropout)])
            self.network = nn.Sequential(*layers)

    def forward(self, expression):
        if self.pathways is not None:
            expression = self.pathways(expression).flatten(1)
        return self.network(expression)
