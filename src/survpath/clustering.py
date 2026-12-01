"""Outcome-independent patient phenotype clusters for AMISL."""
from pathlib import Path
import numpy as np
from .data import Cohort, write_json, read_json
from .tcga import sha256


def feature_identity(cohort, patient):
    return {name: sha256(cohort.path(name)) for name in patient["features"]}


def cluster_cohort(directory, clusters=10, seed=1):
    from sklearn.cluster import KMeans
    if clusters < 1:
        raise ValueError("clusters must be positive")
    cohort = Cohort(directory)
    destination = cohort.root / "clusters"
    destination.mkdir(exist_ok=True)
    for index, patient in enumerate(cohort.patients):
        path = destination / f"{patient['id']}.npy"
        metadata = path.with_suffix(".json")
        identity = feature_identity(cohort, patient)
        expected = {"features": identity, "requested_clusters": clusters, "seed": seed,
                    "algorithm": "sklearn.KMeans", "n_init": 10, "max_iter": 300}
        if path.exists() and metadata.exists():
            stored = read_json(metadata)
            if all(stored.get(k) == v for k, v in expected.items()) and stored.get("labels_sha256") == sha256(path):
                continue
            raise ValueError(f"Stale clusters for {patient['id']}; choose a fresh cohort directory")
        features = cohort.features(index, 768)
        labels = KMeans(n_clusters=min(clusters, len(features)), random_state=seed,
                        n_init=10, max_iter=300).fit_predict(features).astype(np.int64)
        temporary = path.with_suffix(".partial.npy")
        np.save(temporary, labels)
        temporary.replace(path)
        write_json(metadata, {**expected, "patches": len(labels), "labels_sha256": sha256(path)})
        print(f"Clustered {patient['id']}: {len(labels)} patches", flush=True)


def validate_clusters(cohort, clusters):
    for patient in cohort.patients:
        path = cohort.root / "clusters" / f"{patient['id']}.npy"
        record = read_json(path.with_suffix(".json"))
        if record["requested_clusters"] != clusters or record["features"] != feature_identity(cohort, patient):
            raise ValueError(f"Cluster provenance differs for {patient['id']}")
        labels = np.load(path, allow_pickle=False)
        count = sum(len(np.load(cohort.path(name), mmap_mode="r")) for name in patient["features"])
        if labels.shape != (count,) or labels.dtype.kind not in "iu" or (labels < 0).any() or (labels >= clusters).any():
            raise ValueError(f"Invalid phenotype labels for {patient['id']}")
        if sha256(path) != record["labels_sha256"]:
            raise ValueError(f"Changed phenotype labels for {patient['id']}")
