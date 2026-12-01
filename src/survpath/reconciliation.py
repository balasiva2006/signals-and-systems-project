"""Reproducible cohort accounting without outcome-driven patient exclusions."""
from pathlib import Path
import pandas as pd
from .data import Cohort, read_json, write_json
from .tcga import COHORTS, sha256

PAPER_COUNTS = {"blca": 359, "brca": 869, "coadread": 296, "hnsc": 392, "stad": 317}


def reconcile(release, cohorts, output):
    release, cohorts = Path(release), Path(cohorts)
    reports = {}
    for study in COHORTS:
        metadata_path = release / "datasets_csv" / "metadata" / f"tcga_{study}.csv"
        rna_path = release / "datasets_csv" / "raw_rna_data" / "combine" / study / "rna_clean.csv"
        metadata = pd.read_csv(metadata_path)
        rna_ids = set(pd.read_csv(rna_path, usecols=[0]).iloc[:, 0].astype(str))
        metadata_ids = set(metadata.case_id.astype(str))
        splits = [pd.read_csv(release / "splits" / "5foldcv" / f"tcga_{study}" / f"splits_{i}.csv") for i in range(5)]
        members = set().union(*(set(frame[column].dropna().astype(str)) for frame in splits for column in ("train", "val")))
        retained = metadata_ids & rna_ids & members
        cohort = Cohort(cohorts / study)
        if retained != {p["id"] for p in cohort.patients}:
            raise ValueError(f"Prepared {study} cohort is not the documented availability intersection")
        for name, expected in cohort.manifest["provenance"]["files"].items():
            if sha256(release / name) != expected:
                raise ValueError(f"Released source changed: {name}")
        reports[study] = {"paper_patients": PAPER_COUNTS[study], "prepared_patients": len(retained),
            "difference": len(retained) - PAPER_COUNTS[study], "metadata_patients": len(metadata_ids),
            "rna_patients": len(rna_ids), "split_patients": len(members),
            "split_patients_without_rna": sorted(members - rna_ids),
            "split_patients_without_metadata": sorted(members - metadata_ids),
            "eligible_patients_outside_splits": sorted((metadata_ids & rna_ids) - members),
            "slides": sum(len(p["features"]) for p in cohort.patients),
            "source_commit": cohort.manifest["provenance"]["commit"],
            "metadata_sha256": sha256(metadata_path), "rna_sha256": sha256(rna_path),
            "status": "count_matches" if len(retained) == PAPER_COUNTS[study] else "original_paper_membership_unresolved"}
    result = {"policy": "released metadata intersect released RNA intersect released fold membership",
              "no_count_matching_exclusions": True, "cohorts": reports,
              "exact_paper_membership_established": False,
              "resolution_needed": "Original paper patient/slide manifests; counts alone cannot identify missing or additional patients."}
    write_json(output, result)
    return result
