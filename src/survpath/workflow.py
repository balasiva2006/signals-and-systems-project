"""Plan and execute the real-data comparison suite one explicit stage at a time."""
import csv
import copy
import platform
import sys
import subprocess
import importlib.metadata
from pathlib import Path
from .data import read_json, write_json
from .tcga import sha256
from .baselines import MODEL_NAMES, OMICS_ONLY


def prepare_suite(cohorts, manifests, slides, checkpoint, config, output, studies, models, epochs):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Suite output must be empty")
    base = read_json(config)
    root.mkdir(parents=True, exist_ok=True)
    plans, inputs = [], {}
    needs_slides = any(name not in OMICS_ONLY for name in models)
    needs_clusters = any(name.startswith("amisl") for name in models)
    def add(stage, argv, **details):
        plans.append({"stage": stage, "arguments": argv, **details})
    for study in studies:
        data = Path(cohorts).resolve() / study
        manifest = Path(manifests).resolve() / f"{study}.tsv"
        for path in [data / "manifest.json", data / "expression.npy", *sorted((data / "splits").glob("fold_*.json"))]:
            inputs[str(path)] = sha256(path)
        if needs_slides:
            inputs[str(manifest)] = sha256(manifest)
            slide_root = Path(slides).resolve() / study
            add("download", ["download", "--manifest", str(manifest), "--output", str(slide_root)])
            add("extract", ["extract", "--data", str(data), "--slides", str(slide_root),
                             "--checkpoint", str(Path(checkpoint).resolve())])
            add("extract", ["audit", "--data", str(data), "--features"])
        if needs_clusters:
            add("cluster", ["cluster", "--data", str(data), "--clusters", str(base.get("baseline", {}).get("clusters", 10)),
                             "--seed", str(base["seed"])])
        for model in models:
            if model not in MODEL_NAMES:
                raise ValueError(f"Unknown model: {model}")
            configuration = copy.deepcopy(base)
            configuration.update(architecture=model, epochs=epochs)
            configuration.setdefault("baseline", {"pathway_width": 16, "clusters": 10, "heads": 8,
                "landmarks": 64, "kronecker_width": 32, "microbatch": 256,
                "ot_entropy": 0.1, "ot_relaxation": 0.5, "ot_iterations": 100})
            config_path = root / "configs" / f"{model}.json"
            write_json(config_path, configuration)
            inputs[str(config_path)] = sha256(config_path)
            for fold in range(configuration["folds"]):
                destination = root / "runs" / study / model / f"fold_{fold}"
                add("train", ["train", "--data", str(data), "--config", str(config_path),
                              "--output", str(destination), "--fold", str(fold), "--epochs", str(epochs)],
                    output=str(destination), study=study, architecture=model, fold=fold)
    if needs_slides:
        inputs[str(Path(checkpoint).resolve())] = sha256(checkpoint)
    source_root = Path(__file__).parent
    sources = {str(p.resolve()): sha256(p) for p in source_root.rglob("*.py")}
    plan = {"schema": 1, "epochs": epochs, "cohort_policy": "released_availability_intersection",
            "exact_paper_reproduction": False, "studies": studies, "models": models,
            "input_sha256": inputs, "source_sha256": sources, "steps": plans}
    write_json(root / "plan.json", plan)
    return {"plan": str(root / "plan.json"), "training_jobs": sum(p["stage"] == "train" for p in plans),
            "executed": False}


def run_suite(plan_path, stage):
    plan, root = read_json(plan_path), Path(plan_path).resolve().parent
    for path, expected in {**plan["input_sha256"], **plan["source_sha256"]}.items():
        if sha256(path) != expected:
            raise ValueError(f"Locked suite input changed: {path}; prepare a new suite")
    packages = {}
    for name in ("torch", "torchvision", "numpy", "pandas", "scikit-learn", "openslide-python"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    write_json(root / f"environment_{stage}.json", {"python": sys.version, "platform": platform.platform(), "packages": packages})
    for index, step in enumerate(plan["steps"]):
        if stage != "all" and step["stage"] != stage:
            continue
        status_path = root / "status" / f"{index:04d}.json"
        if step["stage"] == "train":
            destination = Path(step["output"])
            if status_path.exists() and read_json(status_path).get("state") == "complete":
                record = read_json(status_path)
                if all((destination / name).exists() and sha256(destination / name) == digest
                       for name, digest in record.get("artifacts", {}).items()) and record.get("artifacts"):
                    continue
                raise ValueError(f"Completed run artifacts changed: {destination}")
        write_json(status_path, {"state": "running", "step": step})
        try:
            arguments = list(step["arguments"])
            if step["stage"] == "train" and (Path(step["output"]) / "latest.pt").exists():
                arguments.append("--resume")
            subprocess.run([sys.executable, "-m", "survpath", *arguments], check=True)
        except Exception as error:
            write_json(status_path, {"state": "failed", "error": str(error), "step": step})
            raise
        record = {"state": "complete", "step": step}
        if step["stage"] == "train":
            record["artifacts"] = {name: sha256(Path(step["output"]) / name)
                                   for name in ("model.pt", "config.json", "split.json",
                                                "train/metrics.json", "train/predictions.csv",
                                                "validation/metrics.json", "validation/predictions.csv")}
        write_json(status_path, record)
    if stage in ("train", "all"):
        summarize_suite(plan_path)


def summarize_suite(plan_path):
    import numpy as np
    plan, root = read_json(plan_path), Path(plan_path).resolve().parent
    results = []
    for study in plan["studies"]:
        for model in plan["models"]:
            steps = [s for s in plan["steps"] if s["stage"] == "train" and s["study"] == study and s["architecture"] == model]
            values, completed = [], 0
            for step in steps:
                directory = Path(step["output"])
                path = directory / "validation" / "metrics.json"
                if not path.exists():
                    path = directory / "metrics.json"
                if path.exists():
                    completed += 1
                    value = read_json(path)["c_index"]
                    if value is not None:
                        values.append(value)
            complete = completed == len(steps) and len(values) == len(steps)
            results.append({"study": study, "model": model, "completed_folds": completed,
                            "valid_folds": len(values), "expected_folds": len(steps),
                            "mean_c_index": float(np.mean(values)) if complete else None,
                            "std_c_index": float(np.std(values)) if complete else None})
    write_json(root / "comparison.json", results)
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results
