"""CTransPath weight adapter using torchvision Swin-T and an independently written stem.

The pretrained parameters are external research assets, not newly trained weights.
The mapping translates the legacy checkpoint namespace; no upstream implementation
is imported. Strict loading prevents silently using a different architecture.
"""
import re
import torch
from torch import nn


class ConvolutionalPatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(), nn.Conv2d(24, 96, 1))
        self.normalization = nn.LayerNorm(96)

    def forward(self, images):
        return self.normalization(self.convolutions(images).permute(0, 2, 3, 1))


def translate_parameter_name(name):
    if name.startswith("module."):
        name = name[7:]
    if name.startswith("head.") or name.endswith("attn_mask"):
        return None
    if name.startswith("patch_embed.proj."):
        return name.replace("patch_embed.proj.", "features.0.convolutions.", 1)
    if name.startswith("patch_embed.norm."):
        return name.replace("patch_embed.norm.", "features.0.normalization.", 1)
    match = re.match(r"layers\.(\d+)\.blocks\.(\d+)\.(.+)", name)
    if match:
        stage, block, tail = match.groups()
        tail = tail.replace("mlp.fc1.", "mlp.0.").replace("mlp.fc2.", "mlp.3.")
        return f"features.{2 * int(stage) + 1}.{block}.{tail}"
    match = re.match(r"layers\.(\d+)\.downsample\.(.+)", name)
    if match:
        stage, tail = match.groups()
        return f"features.{2 * int(stage) + 2}.{tail}"
    return name


def load_ctranspath(checkpoint, device="cuda"):
    from torchvision.models import swin_t
    model = swin_t(weights=None)
    model.features[0] = ConvolutionalPatchEmbedding()
    model.head = nn.Identity()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" not in state:
        raise ValueError("Expected the original CTransPath checkpoint with a model state dictionary")
    expected = model.state_dict()
    translated = {}
    for name, value in state["model"].items():
        target = translate_parameter_name(name)
        if target is not None:
            if target in translated:
                raise ValueError(f"Duplicate translated parameter: {target}")
            # timm stores the deterministic relative index as [49,49], whereas
            # torchvision stores the same indexing sequence as a flat vector.
            if target.endswith("relative_position_index") and target in expected:
                value = value.reshape(expected[target].shape)
            translated[target] = value
    model.load_state_dict(translated, strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)
