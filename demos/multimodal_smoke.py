"""Train the SurvPath architecture on toy data and check both input branches."""

import argparse
import json
from pathlib import Path

import torch

from survpath.model import SurvPath
from survpath.survival import survival_nll


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiment-runs/demos/synthetic-multimodal.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)

    model = SurvPath([[0, 1], [1, 2], [3, 4]], dim=32, dropout=0, pathway_dropout=0)
    expression = torch.randn(6, 5)
    patches = torch.randn(6, 8, 768)
    bins = torch.tensor([0, 1, 2, 3])
    censored = torch.tensor([0, 0, 1, 0])
    optimizer = torch.optim.RAdam(model.parameters(), lr=5e-3, decoupled_weight_decay=True)
    losses = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(expression[:4], patches[:4])
        loss = survival_nll(prediction["logits"], bins, censored)
        assert torch.isfinite(loss)
        loss.backward()
        for branch in (model.tokenizer, model.histology_projection):
            gradients = [parameter.grad for parameter in branch.parameters()]
            assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
            assert any(gradient.abs().sum() > 0 for gradient in gradients)
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.inference_mode():
        output = model(expression[4:], patches[4:], return_attention=True)
        curve = output["survival"]
        assert curve.shape == (2, 4) and torch.isfinite(curve).all()
        assert (curve.diff(dim=-1) <= 0).all()
        assert set(output["attention"]) == {"pathway_to_pathway", "pathway_to_histology", "histology_to_pathway"}

    report = {
        "data": "synthetic RNA, patch features, and survival labels",
        "device": "cpu",
        "optimizer_steps": len(losses),
        "training_losses": losses,
        "gradients_reached_both_modalities": True,
        "synthetic_inference_patients": len(curve),
        "monotone_survival_curves": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
