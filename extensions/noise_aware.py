"""Noise-aware experiment: feature perturbation, patch removal, hazard consistency."""
import math
import torch
from torch.nn import functional as F
from survpath.survival import survival_nll


def perturb_inputs(expression, histology, rna_std=0.02, image_std=0.02, patch_drop=0.1):
    """Noise units are normalized RNA units and per-channel image SD, respectively.

    Image scale is patient-local, never estimated from held-out patients.
    At least one patch is kept per patient. No input tensors are modified.
    """
    if any(not math.isfinite(v) for v in (rna_std, image_std, patch_drop)) or min(rna_std, image_std) < 0 or not 0 <= patch_drop < 1:
        raise ValueError("Invalid corruption settings")
    if histology.ndim != 3 or histology.shape[1] < 1:
        raise ValueError("Expected nonempty patch features [B,H,F]")
    x = expression + rna_std * torch.randn_like(expression)
    scale = histology.detach().std(dim=1, keepdim=True, unbiased=False)
    h = histology + image_std * scale * torch.randn_like(histology)
    mask = torch.rand(histology.shape[:2], device=histology.device) >= patch_drop
    empty = ~mask.any(1)
    if empty.any():
        rows = empty.nonzero(as_tuple=True)[0]
        columns = torch.randint(histology.shape[1], (len(rows),), device=histology.device)
        mask[rows, columns] = True
    return x, h, mask


def noise_aware_loss(model, expression, histology, bins, censored, alpha=0.0,
                     consistency_weight=0.1, rna_std=0.02, image_std=0.02, patch_drop=0.1):
    """Mean clean/corrupted survival NLL + MSE between four hazard probabilities.

    A deterministic clean teacher target prevents ordinary network dropout from
    defining the consistency target. Gradients flow through the corrupted view.
    """
    if not math.isfinite(consistency_weight) or consistency_weight < 0:
        raise ValueError("Invalid consistency weight")
    clean = model(expression, histology)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            target = model(expression, histology)["hazards"]
        x, h, mask = perturb_inputs(expression, histology, rna_std, image_std, patch_drop)
        noisy = model(x, h, mask=mask)
    finally:
        model.train(was_training)
    supervised = 0.5 * (survival_nll(clean["logits"], bins, censored, alpha)
                        + survival_nll(noisy["logits"], bins, censored, alpha))
    consistency = F.mse_loss(noisy["hazards"], target)
    return supervised + consistency_weight * consistency, {
        "supervised": supervised.detach(), "consistency": consistency.detach()}
