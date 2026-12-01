"""Independently written comparators for the SurvPath experiments."""
from torch import nn
import torch
from .histology import HistologyEncoder
from .omics import OmicsEncoder
from .multimodal import CoAttention, Fusion

MODEL_NAMES = ("survpath", "abmil", "amisl", "transmil", "mlp", "snn", "smlp",
               "abmil_cat", "amisl_cat", "transmil_cat", "abmil_kp", "amisl_kp",
               "transmil_kp", "mcat", "motcat")
OMICS_ONLY = ("mlp", "snn", "smlp")


def survival_output(logits):
    hazards = logits.sigmoid()
    survival = torch.cumprod(1 - hazards, dim=-1)
    return {"logits": logits, "hazards": hazards, "survival": survival,
            "risk": -survival.sum(-1), "attention": {}}


class Comparator(nn.Module):
    def __init__(self, name, pathways, genes, config, options):
        super().__init__()
        self.name = name
        dim, dropout = config["dim"], config["dropout"]
        self.microbatch = int(options.get("microbatch", 256))
        if self.microbatch < 1:
            raise ValueError("microbatch must be positive")
        if name in OMICS_ONLY:
            self.omics = OmicsEncoder(name, pathways, genes, dim, dropout,
                                      options.get("pathway_width", 16))
        elif name in ("mcat", "motcat"):
            self.joint = CoAttention(pathways, config["feature_dim"], dim, dropout,
                                     transport=name == "motcat", options=options)
        else:
            family = name.split("_")[0]
            self.histology = HistologyEncoder(family, config["feature_dim"], dim, dropout, options)
            if "_" in name:
                self.omics = OmicsEncoder("smlp", pathways, genes, dim, dropout,
                                          options.get("pathway_width", 16))
                self.fusion = Fusion(dim, name.split("_")[1], dropout,
                                     options.get("kronecker_width", 32))
        self.classifier = nn.Linear(dim, config["bins"])

    def forward(self, expression, histology):
        if self.name in OMICS_ONLY:
            representation = self.omics(expression)
        elif self.name == "motcat":
            # Full evaluation uses all patches; preserve the final partial micro-bag.
            outputs = [survival_output(self.classifier(self.joint(expression, part)))
                       for part in histology.split(self.microbatch, dim=1)]
            hazards = torch.stack([out["hazards"] for out in outputs]).mean(0)
            # Aggregate probabilities, then derive a consistent survival curve.
            return survival_output(torch.logit(hazards.clamp(1e-7, 1 - 1e-7)))
        elif self.name == "mcat":
            representation = self.joint(expression, histology)
        else:
            representation = self.histology(histology)
            if "_" in self.name:
                representation = self.fusion(representation, self.omics(expression))
        return survival_output(self.classifier(representation))


def build_model(cohort, config):
    name = config.get("architecture", "survpath")
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown architecture {name}; choose from {MODEL_NAMES}")
    if name == "survpath":
        from ..model import SurvPath
        return SurvPath(cohort.indices, **config["model"])
    return Comparator(name, cohort.indices, len(cohort.genes), config["model"], config.get("baseline", {}))
