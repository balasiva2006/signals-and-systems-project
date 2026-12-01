"""Reproducible patient-level training, cross-validation, and checkpoint inference."""
import csv
import random
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .data import Cohort, fit_preprocessing, patient_tensors, write_json, read_json
from .baselines import build_model, OMICS_ONLY
from .survival import survival_nll, concordance_index, logrank_test


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validate_config(config):
    if config.get("epochs") is None:
        raise ValueError("Specify --epochs explicitly; the paper does not establish a definitive epoch count")
    for key in ("epochs", "max_patches", "folds"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["folds"] < 2 or config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid folds or optimizer configuration")


@torch.no_grad()
def evaluate(model, cohort, indices, preprocessing, config, device):
    model.eval()
    rows = []
    for index in indices:
        x, h, y, c = patient_tensors(cohort, index, preprocessing, config, device)
        result = model(x, h)
        rows.append({"id": cohort.patients[index]["id"], "time": float(cohort.times[index]),
                     "censored": int(cohort.censored[index]), "risk": result["risk"].item(),
                     "nll": survival_nll(result["logits"], y, c, config.get("alpha", 0)).item(),
                     **{f"survival_{k}": float(v) for k, v in enumerate(result["survival"][0].tolist())}})
    return rows


def summarize(rows, threshold=None):
    times, censored, risks = ([r[key] for r in rows] for key in ("time", "censored", "risk"))
    result = {"patients": len(rows), "nll": float(np.mean([r["nll"] for r in rows])),
              "c_index": concordance_index(times, censored, risks)}
    if threshold is not None:
        result.update(risk_threshold=threshold,
                      logrank_p=logrank_test(times, censored, np.array(risks) >= threshold))
    return result


def save_predictions(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_fold(cohort, train, validation, config, directory, resume=False):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise FileExistsError(f"Use a new output directory: {directory}")
    if resume and not (directory / "latest.pt").is_file():
        raise FileNotFoundError("Resume requires latest.pt from a completed epoch")
    directory.mkdir(parents=True, exist_ok=True)
    if set(train) & set(validation) or not train or not validation:
        raise ValueError("Training/validation must be nonempty and disjoint")
    seed_everything(config["seed"])
    rng = np.random.default_rng(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the GPU environment and check nvidia-smi")
    preprocessing = fit_preprocessing(cohort, train, config["model"]["bins"],
                                      config["normalization"], config["bin_scope"])
    model = build_model(cohort, config).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], decoupled_weight_decay=True)
    scheduler = None
    if config.get("scheduler") == "cosine":
        total_steps = config["epochs"] * len(train)
        warmup = config.get("warmup_epochs", 1) * len(train)
        def learning_rate_factor(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    labels = np.searchsorted(preprocessing["edges"], cohort.times[train], side="right") * 2 + cohort.censored[train]
    counts = Counter(labels)
    probabilities = np.array([1 / counts[label] for label in labels])
    probabilities /= probabilities.sum()
    from .tcga import sha256
    provenance = {"manifest": sha256(cohort.root / "manifest.json"),
                  "expression": sha256(cohort.path(cohort.manifest["expression_matrix"]))}
    history, start_epoch = [], 0
    if resume:
        saved = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
        if saved["config"] != config or saved.get("data_identity") != provenance:
            raise ValueError("Resume configuration or cohort differs from saved checkpoint")
        if saved["train_ids"] != [cohort.patients[i]["id"] for i in train] or saved["validation_ids"] != [cohort.patients[i]["id"] for i in validation]:
            raise ValueError("Resume split differs from saved checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = saved["numpy_generator"]
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        history, start_epoch = saved["history"], saved["epoch"]
    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        losses = []
        order = rng.choice(train, size=len(train), replace=True, p=probabilities) if config.get("weighted_sampling") else rng.permutation(train)
        for index in order:
            x, h, y, c = patient_tensors(cohort, index, preprocessing, config, device, rng)
            # MOTCat Algorithm 1 alternates a fixed OT solve and a network update
            # for each micro-bag. Other architectures use one update per patient.
            bags = h.split(model.microbatch, dim=1) if config.get("architecture") == "motcat" else [h]
            patient_losses = []
            for bag in bags:
                optimizer.zero_grad(set_to_none=True)
                loss = survival_nll(model(x, bag)["logits"], y, c, config.get("alpha", 0))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                patient_losses.append(loss.item())
            if scheduler is not None:
                scheduler.step()
            losses.append(float(np.mean(patient_losses)))
        rows = evaluate(model, cohort, validation, preprocessing, config, device)
        metrics = summarize(rows)
        history.append({"epoch": epoch + 1, "training_nll": float(np.mean(losses)),
                        "validation_nll": metrics["nll"], "validation_c_index": metrics["c_index"]})
        write_json(directory / "history.json", history)
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": config, "preprocessing": preprocessing, "genes": cohort.genes,
                    "data_identity": provenance, "history": history,
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "numpy_generator": rng.bit_generator.state, "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    "pathways": cohort.pathways, "risk_threshold": None,
                    "train_ids": [cohort.patients[i]["id"] for i in train],
                    "validation_ids": [cohort.patients[i]["id"] for i in validation]}, directory / "latest.partial.pt")
        (directory / "latest.partial.pt").replace(directory / "latest.pt")
        print(f"{directory.name} epoch {epoch+1}/{config['epochs']}: train NLL={np.mean(losses):.4f}, "
              f"validation C={metrics['c_index']}", flush=True)
    # Fixed final epoch, avoiding validation-driven checkpoint selection.
    rows = evaluate(model, cohort, validation, preprocessing, config, device)
    train_rows = evaluate(model, cohort, train, preprocessing, config, device)
    threshold = float(np.median([r["risk"] for r in train_rows]))
    metrics = {"partition": "validation", **summarize(rows, threshold)}
    checkpoint = {"model": model.state_dict(), "config": config, "preprocessing": preprocessing,
                  "data_identity": provenance,
                  "genes": cohort.genes, "pathways": cohort.pathways, "risk_threshold": threshold,
                  "train_ids": [cohort.patients[i]["id"] for i in train],
                  "validation_ids": [cohort.patients[i]["id"] for i in validation]}
    torch.save(checkpoint, directory / "model.pt")
    write_json(directory / "history.json", history)
    write_json(directory / "config.json", config)
    write_json(directory / "split.json", {"train": checkpoint["train_ids"], "validation": checkpoint["validation_ids"]})
    write_json(directory / "train" / "metrics.json", {"partition": "train", **summarize(train_rows)})
    save_predictions(directory / "train" / "predictions.csv", train_rows)
    write_json(directory / "validation" / "metrics.json", metrics)
    save_predictions(directory / "validation" / "predictions.csv", rows)
    from .plots import plot_run
    plot_run(directory, history, rows, threshold)
    return metrics, rows


def run_training(data, config_path, output, cross_validate=False, split=None, epochs=None, fold=None, resume=False):
    config, cohort = read_json(config_path), Cohort(data)
    if epochs is not None:
        config["epochs"] = epochs
    validate_config(config)
    lookup = {p["id"]: i for i, p in enumerate(cohort.patients)}
    if split:
        raw = read_json(split)
        if any(len(raw[k]) != len(set(raw[k])) for k in ("train", "validation")):
            raise ValueError("Duplicate patient IDs in split")
        splits = [([lookup[p] for p in raw["train"]], [lookup[p] for p in raw["validation"]])]
    else:
        splits = []
        for index in range(config["folds"]):
            raw = read_json(Path(data) / "splits" / f"fold_{index}.json")
            splits.append(([lookup[p] for p in raw["train"]], [lookup[p] for p in raw["validation"]]))
    if fold is not None and not 0 <= fold < len(splits):
        raise ValueError("Fold index out of range")
    # Fail before any GPU work if a feature is absent or a split is invalid.
    for train, validation in splits:
        if len(train) != len(set(train)) or len(validation) != len(set(validation)) or set(train) & set(validation):
            raise ValueError("Invalid patient split")
    missing = [] if config.get("architecture") in OMICS_ONLY else [
        p for record in cohort.patients for p in record["features"] if not cohort.path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} feature files; first: {missing[0]}")
    if config.get("architecture", "").startswith("amisl"):
        from .clustering import validate_clusters
        validate_clusters(cohort, config.get("baseline", {}).get("clusters", 10))
    if not cross_validate:
        return train_fold(cohort, *splits[fold or 0], config, output, resume)[0]
    if split:
        raise ValueError("--split is for a single training run")
    summaries = []
    for fold, (train, validation) in enumerate(splits):
        destination = Path(output) / f"fold_{fold}"
        metrics, _ = train_fold(cohort, train, validation, config, destination,
                                resume and (destination / "latest.pt").exists())
        summaries.append(metrics)
    values = [m["c_index"] for m in summaries if m["c_index"] is not None]
    result = {"partition": "validation", "independent_test_set": False,
              "folds": summaries, "mean_c_index": float(np.mean(values)) if values else None,
              "std_c_index": float(np.std(values)) if values else None,
              "valid_c_index_folds": len(values)}
    write_json(Path(output) / "validation" / "cross_validation.json", result)
    return result


def load_model(checkpoint_path, cohort, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["genes"] != cohort.genes or list(checkpoint["pathways"].items()) != list(cohort.pathways.items()):
        raise ValueError("Inference gene/pathway names and order must match the checkpoint")
    model = build_model(cohort, checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint
