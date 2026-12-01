"""Integrated gradients along a joint straight-line path from a zero baseline."""
import torch


def _integrate(function, inputs, steps):
    if steps < 2:
        raise ValueError("At least two integration intervals required")
    total = [torch.zeros_like(x) for x in inputs]
    for i in range(steps + 1):
        scaled = [(x.detach() * (i / steps)).requires_grad_(True) for x in inputs]
        gradients = torch.autograd.grad(function(*scaled).sum(), scaled)
        weight = 0.5 if i in (0, steps) else 1.0
        for accumulator, gradient in zip(total, gradients):
            accumulator.add_(gradient.detach(), alpha=weight / steps)
    attribution = [x.detach() * gradient for x, gradient in zip(inputs, total)]
    with torch.no_grad():
        difference = function(*inputs) - function(*[torch.zeros_like(x) for x in inputs])
    delta = difference - sum(a.flatten(1).sum(1) for a in attribution)
    return attribution, delta


def integrated_gradients(model, expression, histology, steps=64):
    """Return input gene/patch attribution and separate token-level pathway attribution.

    Token attributions use a token-space zero baseline, so their completeness delta
    is separate. Overlapping pathways must not be added to gene attributions.
    """
    was_training = model.training
    model.eval()
    try:
        (genes, patches), delta = _integrate(
            lambda x, h: model(x, h)["risk"], (expression, histology), steps)
        with torch.no_grad():
            p = model.tokenizer(expression)
            h = model.histology_projection(histology)
        (pathways, histology_tokens), token_delta = _integrate(
            lambda x, y: model.forward_tokens(x, y)["risk"], (p, h), steps)
        return {"gene_attribution": genes, "patch_attribution": patches.sum(-1),
                "pathway_attribution": pathways.sum(-1),
                "histology_token_attribution": histology_tokens.sum(-1),
                "input_completeness_delta": delta, "token_completeness_delta": token_delta}
    finally:
        model.train(was_training)
