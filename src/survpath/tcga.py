"""Original import code for the attributed TCGA release; no author code is imported."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .data import write_json, Cohort

RELEASE = "3f73ddd6705ec67d643020c5bb04fb13f9f382cc"
COHORTS = ("blca", "brca", "coadread", "hnsc", "stad")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_cohort(release_dir, study, output):
    source, destination = Path(release_dir), Path(output)
    if study not in COHORTS:
        raise ValueError("Unknown TCGA cohort")
    if (destination / "manifest.json").exists():
        raise FileExistsError("Cohort manifest already exists")
    tables = source / "datasets_csv"
    metadata_path = tables / "metadata" / f"tcga_{study}.csv"
    rna_path = tables / "raw_rna_data" / "combine" / study / "rna_clean.csv"
    signatures_path = tables / "metadata" / "combine_signatures.csv"
    metadata = pd.read_csv(metadata_path)
    rna = pd.read_csv(rna_path, index_col=0)
    rna.index = rna.index.astype(str)
    rna = rna[~rna.index.duplicated(keep="first")]
    signatures = pd.read_csv(signatures_path)
    if len(signatures.columns) != 331 or len(rna.columns) != 4999:
        raise ValueError("Expected the released combined 331 pathways and 4999 genes")
    genes = sorted(rna.columns)
    available = set(genes)
    pathways = {name: sorted(set(signatures[name].dropna()) & available) for name in signatures}
    if any(not values for values in pathways.values()):
        raise ValueError("A pathway has no expression genes")
    split_root = source / "splits" / "5foldcv" / f"tcga_{study}"
    split_data, members = [], set()
    for fold in range(5):
        frame = pd.read_csv(split_root / f"splits_{fold}.csv")
        split = {"train": frame.train.dropna().astype(str).tolist(),
                 "validation": frame.val.dropna().astype(str).tolist()}
        if set(split["train"]) & set(split["validation"]):
            raise ValueError("Released split contains overlapping patients")
        members.update(split["train"] + split["validation"])
        split_data.append(split)
    records, rows, slide_rows, excluded = [], [], [], []
    for case, slides in metadata.groupby("case_id", sort=False):
        if case not in members:
            continue
        if case not in rna.index:
            excluded.append({"patient": case, "reason": "absent from released RNA table"})
            continue
        if slides[["survival_months_dss", "censorship_dss"]].nunique().max() != 1:
            raise ValueError(f"Inconsistent patient labels: {case}")
        first = slides.iloc[0]
        if not np.isfinite(first.survival_months_dss) or first.censorship_dss not in (0, 1):
            raise ValueError(f"Invalid DSS label: {case}")
        names = list(dict.fromkeys(slides.slide_id.astype(str)))
        records.append({"id": case, "site": str(first.site), "time": float(first.survival_months_dss),
                        "censored": int(first.censorship_dss),
                        "features": [f"features/{Path(name).stem}.npy" for name in names]})
        rows.append(rna.loc[case, genes].to_numpy(dtype=np.float32))
        slide_rows.extend({"case_id": case, "slide_id": name} for name in names)
    retained = {r["id"] for r in records}
    absent = members - retained - {r["patient"] for r in excluded}
    if absent:
        raise ValueError(f"Missing metadata for {sorted(absent)}")
    # The released loader intersects each supplied split with available RNA.
    # Preserve that membership operation, but make every exclusion auditable.
    for split in split_data:
        for key in split:
            split[key] = [patient for patient in split[key] if patient in retained]
    matrix = np.stack(rows)
    if not np.isfinite(matrix).all():
        raise ValueError("Expression contains nonfinite values")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("features", "coordinates", "splits"):
        (destination / name).mkdir(exist_ok=True)
    np.save(destination / "expression.npy", matrix)
    write_json(destination / "excluded_patients.json", excluded)
    for fold, split in enumerate(split_data):
        write_json(destination / "splits" / f"fold_{fold}.json", split)
    with (destination / "slides.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "slide_id"])
        writer.writeheader()
        writer.writerows(slide_rows)
    files = [metadata_path, rna_path, signatures_path, *split_root.glob("splits_*.csv")]
    provenance = {"source": "https://github.com/mahmoodlab/SurvPath", "commit": RELEASE,
                  "files": {str(p.relative_to(source)).replace('\\', '/'): sha256(p) for p in files}}
    write_json(destination / "manifest.json", {"study": study, "endpoint": "DSS", "time_unit": "months",
               "genes": genes, "pathways": pathways, "patients": records,
               "expression_matrix": "expression.npy", "provenance": provenance})
    return {"study": study, "patients": len(records), "slides": len(slide_rows), "pathways": len(pathways),
            "genes": len(genes), "excluded_without_rna": len(excluded)}


def audit_cohort(directory, inspect_features=False):
    cohort = Cohort(directory)
    lookup = {p["id"]: i for i, p in enumerate(cohort.patients)}
    validation_ids = []
    from .data import read_json
    for fold in range(5):
        split = read_json(cohort.root / "splits" / f"fold_{fold}.json")
        train, val = split["train"], split["validation"]
        if not train or not val or len(train) != len(set(train)) or len(val) != len(set(val)):
            raise ValueError("Invalid split membership")
        if set(train) & set(val) or (set(train) | set(val)) != set(lookup):
            raise ValueError("Fold must partition the cohort")
        validation_ids.extend(val)
    if len(validation_ids) != len(set(validation_ids)) or set(validation_ids) != set(lookup):
        raise ValueError("Each patient must be held out exactly once")
    missing = [f for p in cohort.patients for f in p["features"] if not cohort.path(f).is_file()]
    if inspect_features and not missing:
        for i in range(len(cohort.patients)):
            cohort.features(i, 768)
    return {"patients": len(cohort.patients), "pathways": len(cohort.pathways),
            "genes": len(cohort.genes), "missing_feature_files": missing,
            "ready_for_training": not missing}
