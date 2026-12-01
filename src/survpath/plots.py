"""Headless scientific figures for training, survival curves, and attribution."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .survival import kaplan_meier


def plot_run(directory, history, rows, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot([h["epoch"] for h in history], [h["training_nll"] for h in history], label="Training")
    axes[0].plot([h["epoch"] for h in history], [h["validation_nll"] for h in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Negative log-likelihood", title="Optimization")
    for high, label in ((False, "Lower risk"), (True, "Higher risk")):
        subset = [r for r in rows if (r["risk"] >= threshold) == high]
        if subset:
            x, y = kaplan_meier([r["time"] for r in subset], [r["censored"] for r in subset])
            axes[1].step(x, y, where="post", label=f"{label} (n={len(subset)})")
    axes[1].set(xlabel="Follow-up time (dataset units)", ylabel="Survival probability", ylim=(0, 1.03),
                title="Validation Kaplan-Meier curves")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(Path(directory) / "training_and_survival.png", dpi=160)
    plt.close(fig)


def plot_explanation(directory, names, scores, attention):
    order = np.argsort(np.abs(scores))[-12:]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].barh([names[i] for i in order], scores[order], color=["#bf4b45" if s > 0 else "#287f8e" for s in scores[order]])
    axes[0].set(xlabel="Integrated-gradient attribution to risk", title="Pathway token attribution")
    im = axes[1].imshow(attention, aspect="auto", cmap="viridis")
    axes[1].set(xlabel="Patch index", ylabel="Pathway index", title="Pathway-query to patch-key attention")
    fig.colorbar(im, ax=axes[1], label="Attention probability")
    fig.savefig(Path(directory) / "explanation.png", dpi=160)
    plt.close(fig)
