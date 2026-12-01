"""Patient-level data with explicitly recorded survival preprocessing."""
import json
from pathlib import Path
import numpy as np
import torch


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Cohort:
    def __init__(self, directory):
        self.root = Path(directory)
        self.manifest = read_json(self.root / "manifest.json")
        self.genes = self.manifest["genes"]
        self.pathways = self.manifest["pathways"]
        self.patients = self.manifest["patients"]
        if not self.genes or len(self.genes) != len(set(self.genes)):
            raise ValueError("Gene names must be unique")
        lookup = {g: i for i, g in enumerate(self.genes)}
        self.indices = []
        for name, genes in self.pathways.items():
            if not genes or len(genes) != len(set(genes)) or any(g not in lookup for g in genes):
                raise ValueError(f"Invalid pathway: {name}")
            self.indices.append([lookup[g] for g in genes])
        if not self.indices or not self.patients:
            raise ValueError("Empty cohort/pathways")
        ids = [p["id"] for p in self.patients]
        if len(ids) != len(set(ids)):
            raise ValueError("Patient IDs must be unique")
        for patient in self.patients:
            if patient["censored"] not in (0, 1) or not np.isfinite(patient["time"]) or patient["time"] < 0:
                raise ValueError(f"Invalid labels: {patient['id']}")
            if not patient["features"]:
                raise ValueError(f"No slides assigned: {patient['id']}")
        self.expression = self._load(self.manifest["expression_matrix"])
        if self.expression.shape != (len(self.patients), len(self.genes)):
            raise ValueError("Expression matrix does not match ordered patients/genes")
        self.times = np.array([p["time"] for p in self.patients], dtype=float)
        self.censored = np.array([p["censored"] for p in self.patients], dtype=int)

    def path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("File must be inside the cohort directory")
        return path

    def _load(self, relative):
        array = np.load(self.path(relative), allow_pickle=False, mmap_mode="r")
        if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"Invalid numeric array: {relative}")
        return np.asarray(array, dtype=np.float32)

    def features(self, index, feature_dim, max_patches=None, rng=None, return_indices=False):
        bags = [self._load(p) for p in self.patients[index]["features"]]
        if any(b.ndim != 2 or b.shape[1] != feature_dim or not len(b) for b in bags):
            raise ValueError(f"Expected nonempty patch arrays with {feature_dim} columns")
        counts = np.array([len(b) for b in bags])
        if max_patches is not None and counts.sum() > max_patches:
            # Select global rows without concatenating an entire multi-slide bag first.
            chosen = rng.choice(counts.sum(), max_patches, replace=False)
            offsets = np.r_[0, counts.cumsum()]
            result = np.empty((max_patches, feature_dim), dtype=np.float32)
            for i, bag in enumerate(bags):
                use = (chosen >= offsets[i]) & (chosen < offsets[i + 1])
                result[use] = bag[chosen[use] - offsets[i]]
            return (result, chosen) if return_indices else result
        result = np.concatenate(bags)
        return (result, np.arange(len(result))) if return_indices else result


def fit_preprocessing(cohort, train, bins, normalization="global_minmax", bin_scope="cohort"):
    if bin_scope not in ("cohort", "training"):
        raise ValueError("bin_scope must be cohort or training")
    selected = np.arange(len(cohort.patients)) if bin_scope == "cohort" else np.asarray(train)
    events = cohort.times[selected][cohort.censored[selected] == 0]
    if len(events) < bins:
        raise ValueError("Too few observed events for time quantiles")
    edges = np.quantile(events, np.arange(1, bins) / bins)
    if len(np.unique(edges)) != len(edges):
        raise ValueError("Repeated event-time quantiles")
    x = cohort.expression[train]
    state = {"edges": edges.tolist(), "bin_scope": bin_scope, "normalization": normalization}
    if normalization == "global_minmax":
        state.update(minimum=float(x.min()), maximum=float(x.max()), restore_zeros=True)
    elif normalization == "gene_zscore":
        std = x.std(0)
        std[std < 1e-8] = 1
        state.update(mean=x.mean(0).tolist(), std=std.tolist())
    else:
        raise ValueError("Unknown expression normalization")
    return state


def normalize_expression(x, state):
    if state["normalization"] == "global_minmax":
        span = state["maximum"] - state["minimum"]
        scaled = 2 * (x - state["minimum"]) / (span if span else 1) - 1
        return np.where(x == 0, 0, scaled)
    return (x - np.array(state["mean"])) / np.array(state["std"])


def patient_tensors(cohort, index, preprocessing, config, device, rng=None):
    x = normalize_expression(cohort.expression[index], preprocessing)
    from .baselines import OMICS_ONLY
    architecture = config.get("architecture", "survpath")
    h = None
    if architecture not in OMICS_ONLY:
        h, selected = cohort.features(index, config["model"]["feature_dim"],
                                     config["max_patches"] if rng is not None else None, rng, return_indices=True)
        h = torch.as_tensor(h, dtype=torch.float32, device=device)[None]
        if architecture.startswith("amisl"):
            labels = np.load(cohort.root / "clusters" / f"{cohort.patients[index]['id']}.npy", allow_pickle=False)
            h = {"features": h, "clusters": torch.as_tensor(labels[selected], dtype=torch.long, device=device)[None]}
    y = int(np.searchsorted(preprocessing["edges"], cohort.times[index], side="right"))
    return (torch.as_tensor(x, dtype=torch.float32, device=device)[None],
            h,
            torch.tensor([y], dtype=torch.long, device=device),
            torch.tensor([cohort.censored[index]], dtype=torch.float32, device=device))
