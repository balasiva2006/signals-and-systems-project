"""Paper equation (2), implemented without a histology-by-histology matrix."""
import torch
from torch import nn


class PathwayTokenizer(nn.Module):
    """Independent two-layer encoders; overlapping genes retain shared inputs."""

    def __init__(self, pathways, dim=256, dropout=0.25):
        super().__init__()
        if not pathways or any(not p for p in pathways):
            raise ValueError("At least one nonempty pathway is required")
        self.encoders = nn.ModuleList()
        for i, genes in enumerate(pathways):
            if min(genes) < 0 or len(set(genes)) != len(genes):
                raise ValueError("Pathway indices must be unique and nonnegative")
            self.register_buffer(f"indices_{i}", torch.tensor(genes, dtype=torch.long))
            self.encoders.append(nn.Sequential(
                nn.Linear(len(genes), dim), nn.ELU(), nn.AlphaDropout(dropout),
                nn.Linear(dim, dim), nn.ELU(), nn.AlphaDropout(dropout),
            ))

    def forward(self, expression):
        return torch.stack([
            encoder(expression.index_select(-1, getattr(self, f"indices_{i}")))
            for i, encoder in enumerate(self.encoders)
        ], dim=1)


class MultimodalAttention(nn.Module):
    """Shared single-head Q/K/V; pathway queries see all keys, patches only pathways.

    Memory for attention is O(P^2 + 2PH), never O(H^2).
    Returned weights are probabilities before dropout, with query-first axes.
    """

    def __init__(self, dim, dropout=0.0, head_dim=None, pre_norm=False):
        super().__init__()
        head_dim = head_dim or dim
        self.input_norm = nn.LayerNorm(dim) if pre_norm else nn.Identity()
        self.qkv = nn.Linear(dim, 3 * head_dim, bias=False)
        self.scale = head_dim ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(self, pathways, histology, mask=None, return_attention=False):
        b, h, _ = histology.shape
        p = pathways.shape[1]
        if p == 0 or h == 0:
            raise ValueError("Both modalities must contain tokens")
        if mask is None:
            mask = torch.ones((b, h), dtype=torch.bool, device=histology.device)
        if mask.shape != (b, h) or mask.dtype != torch.bool or not mask.any(1).all():
            raise ValueError("mask must be boolean [batch, patches] with valid patches per patient")
        # Clear padding before projection, including arbitrary values in padded rows.
        histology = histology.masked_fill(~mask.unsqueeze(-1), 0)
        q, k, v = self.qkv(self.input_norm(torch.cat((pathways, histology), dim=1))).chunk(3, dim=-1)
        key_mask = torch.cat((torch.ones((b, p), dtype=torch.bool, device=mask.device), mask), 1)
        top_scores = (q[:, :p] @ k.transpose(-1, -2)) * self.scale
        top = top_scores.masked_fill(~key_mask[:, None, :], -torch.inf).softmax(-1)
        bottom = ((q[:, p:] @ k[:, :p].transpose(-1, -2)) * self.scale).softmax(-1)
        bottom = bottom * mask.unsqueeze(-1)
        out_p = self.dropout(top) @ v
        out_h = self.dropout(bottom) @ v[:, :p]
        weights = None
        if return_attention:
            weights = {"pathway_to_pathway": top[:, :, :p],
                       "pathway_to_histology": top[:, :, p:],
                       "histology_to_pathway": bottom}
        return out_p, out_h, weights


class SurvPath(nn.Module):
    """Feature-level SURVPATH. Inputs: expression [B,G], patch features [B,H,F]."""

    def __init__(self, pathways, feature_dim=768, dim=256, bins=4,
                 dropout=0.1, pathway_dropout=0.25, head_dim=None):
        super().__init__()
        if min(feature_dim, dim, bins) < 1:
            raise ValueError("Dimensions and number of bins must be positive")
        self.tokenizer = PathwayTokenizer(pathways, dim, pathway_dropout)
        self.histology_projection = nn.Linear(feature_dim, dim)
        hidden = head_dim or dim
        self.attention = MultimodalAttention(dim, head_dim=hidden, pre_norm=True)
        self.feed_forward = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                         nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(nn.Linear(2 * hidden, dim // 4 or 1), nn.ReLU(),
                                        nn.Linear(dim // 4 or 1, bins))

    def forward_tokens(self, pathway_tokens, histology_tokens, mask=None, return_attention=False):
        p, h, weights = self.attention(pathway_tokens, histology_tokens, mask, return_attention)
        p, h = self.norm(self.feed_forward(p)), self.norm(self.feed_forward(h))
        if mask is None:
            pooled_h = h.mean(1)
        else:
            pooled_h = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        logits = self.classifier(torch.cat((p.mean(1), pooled_h), -1))
        hazards = logits.sigmoid()
        survival = (1 - hazards).cumprod(-1)
        return {"logits": logits, "hazards": hazards, "survival": survival,
                "risk": -survival.sum(-1), "attention": weights}

    def forward(self, expression, histology, mask=None, return_attention=False):
        if expression.ndim != 2 or histology.ndim != 3 or expression.shape[0] != histology.shape[0]:
            raise ValueError("Expected expression [B,G] and histology [B,H,F]")
        if mask is not None:
            histology = histology.masked_fill(~mask.unsqueeze(-1), 0)
        return self.forward_tokens(self.tokenizer(expression), self.histology_projection(histology),
                                   mask, return_attention)
