"""Public workflow for real TCGA data, frozen features, training, and interpretation."""
import argparse
from pathlib import Path
from .data import read_json, write_json


def parser_for_cli():
    parser = argparse.ArgumentParser(description="Independent SURVPATH implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Import released real RNA, pathways, labels, and folds")
    prepare.add_argument("--release", default="data/released")
    prepare.add_argument("--study", choices=["blca", "brca", "coadread", "hnsc", "stad"], required=True)
    prepare.add_argument("--output", required=True)
    audit = sub.add_parser("audit", help="Check data and folds without running a model")
    audit.add_argument("--data", required=True)
    audit.add_argument("--features", action="store_true")
    manifest = sub.add_parser("gdc-manifest", help="Resolve exact slide filenames for GDC download")
    manifest.add_argument("--data", required=True)
    manifest.add_argument("--output", required=True)
    weights = sub.add_parser("fetch-weights", help="Download the cited CTransPath checkpoint")
    weights.add_argument("--output", default="data/weights/ctranspath.pth")
    download = sub.add_parser("download", help="Resume GDC slides with disk and checksum checks")
    download.add_argument("--manifest", required=True)
    download.add_argument("--output", required=True)
    download.add_argument("--reserve-gb", type=float, default=50)
    cluster = sub.add_parser("cluster", help="Fit outcome-independent AMISL phenotype clusters")
    cluster.add_argument("--data", required=True)
    cluster.add_argument("--clusters", type=int, default=10)
    cluster.add_argument("--seed", type=int, default=1)
    reconcile = sub.add_parser("reconcile", help="Account for released versus paper cohort membership")
    reconcile.add_argument("--release", default="data/released")
    reconcile.add_argument("--cohorts", default="data/cohorts")
    reconcile.add_argument("--output", default="data/cohort_reconciliation.json")
    from .baselines import MODEL_NAMES
    from .tcga import COHORTS
    suite = sub.add_parser("prepare-suite", help="Write a locked comparison plan without executing it")
    suite.add_argument("--cohorts", default="data/cohorts")
    suite.add_argument("--manifests", default="data/manifests")
    suite.add_argument("--slides", default="data/slides")
    suite.add_argument("--checkpoint", default="data/weights/ctranspath.pth")
    suite.add_argument("--config", default="configs/paper.json")
    suite.add_argument("--output", required=True)
    suite.add_argument("--studies", nargs="+", choices=COHORTS, default=list(COHORTS))
    suite.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    suite.add_argument("--epochs", type=int, required=True)
    execute = sub.add_parser("run-suite", help="Execute explicitly selected stages of a locked plan")
    execute.add_argument("--plan", required=True)
    execute.add_argument("--stage", choices=["download", "extract", "cluster", "train", "all"], required=True)
    report = sub.add_parser("summarize-suite", help="Collect measured fold results, leaving incomplete cells empty")
    report.add_argument("--plan", required=True)
    extract = sub.add_parser("extract", help="Segment, sample patches, and extract frozen CTransPath features")
    extract.add_argument("--data", required=True)
    extract.add_argument("--slides", required=True)
    extract.add_argument("--checkpoint", default="data/weights/ctranspath.pth")
    extract.add_argument("--batch-size", type=int, default=64)
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--native-mpp", type=float)
    extract.add_argument("--target-mpp", type=float, default=0.5)
    extract.add_argument("--tissue-fraction", type=float, default=0.5)
    for name in ("train", "cross-validate"):
        command = sub.add_parser(name)
        command.add_argument("--data", required=True)
        command.add_argument("--config", default="configs/paper.json")
        command.add_argument("--output", required=True)
        command.add_argument("--epochs", type=int, required=True)
        command.add_argument("--resume", action="store_true")
        if name == "train":
            command.add_argument("--fold", type=int, default=0)
    for name in ("predict", "explain"):
        command = sub.add_parser(name)
        command.add_argument("--data", required=True)
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--device", default="cuda")
        if name == "predict":
            command.add_argument("--partition", choices=["validation", "train", "all"], default="validation")
        else:
            command.add_argument("--patient", required=True)
            command.add_argument("--steps", type=int, default=128)
    overlay = sub.add_parser("overlay", help="Render one slide's patch attributions over its image")
    overlay.add_argument("--explanation", required=True)
    overlay.add_argument("--slide", required=True)
    overlay.add_argument("--output", required=True)
    return parser


def inference(args):
    import numpy as np
    import torch
    from .data import Cohort, patient_tensors
    from .engine import load_model, evaluate, save_predictions, summarize
    cohort = Cohort(args.data)
    model, checkpoint = load_model(args.checkpoint, cohort, args.device)
    if args.command == "explain" and checkpoint["config"].get("architecture", "survpath") != "survpath":
        raise ValueError("The pathway/patch interpretation command is specific to SURVPATH checkpoints")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    ids = [p["id"] for p in cohort.patients]
    if args.command == "predict":
        chosen = ids if args.partition == "all" else checkpoint[f"{args.partition}_ids"]
        indices = [ids.index(patient) for patient in chosen]
        rows = evaluate(model, cohort, indices, checkpoint["preprocessing"], checkpoint["config"], args.device)
        save_predictions(output / "predictions.csv", rows)
        metrics = summarize(rows, checkpoint.get("risk_threshold"))
        metrics.update(partition=args.partition, training_patient_overlap=len(set(chosen) & set(checkpoint["train_ids"])))
        write_json(output / "metrics.json", metrics)
        return
    from .interpret import integrated_gradients
    from .plots import plot_explanation
    if args.patient not in ids:
        raise ValueError(f"Unknown patient: {args.patient}")
    index = ids.index(args.patient)
    x, h, _, _ = patient_tensors(cohort, index, checkpoint["preprocessing"], checkpoint["config"], args.device)
    attribution = integrated_gradients(model, x, h, args.steps)
    with torch.no_grad():
        result = model(x, h, return_attention=True)
    arrays = {k: v.detach().cpu().numpy() for k, v in attribution.items()}
    arrays.update({k: v.detach().cpu().numpy() for k, v in result["attention"].items()})
    np.savez_compressed(output / "attributions.npz", **arrays)
    slides, offset = [], 0
    for relative in cohort.patients[index]["features"]:
        count = len(np.load(cohort.path(relative), mmap_mode="r"))
        name = Path(relative).stem
        slides.append({"name": name, "start": offset, "end": offset + count})
        coordinate_path = cohort.root / "coordinates" / f"{name}.npy"
        if coordinate_path.exists():
            np.save(output / f"{name}_coordinates.npy", np.load(coordinate_path))
            write_json(output / f"{name}_spatial.json", read_json(cohort.root / "coordinates" / f"{name}.json"))
        offset += count
    write_json(output / "explanation.json", {"patient": args.patient, "risk": result["risk"].item(),
               "genes": cohort.genes, "pathways": list(cohort.pathways), "slides": slides, "steps": args.steps,
               "input_baseline": "zero in normalized expression and histology feature spaces",
               "token_baseline": "zero in both token spaces",
               "input_completeness_delta": float(arrays["input_completeness_delta"][0]),
               "token_completeness_delta": float(arrays["token_completeness_delta"][0])})
    plot_explanation(output, list(cohort.pathways), arrays["pathway_attribution"][0], arrays["pathway_to_histology"][0])


def main():
    args = parser_for_cli().parse_args()
    if args.command == "prepare":
        from .tcga import prepare_cohort
        print(prepare_cohort(args.release, args.study, args.output))
    elif args.command == "audit":
        from .tcga import audit_cohort
        result = audit_cohort(args.data, args.features)
        write_json(Path(args.data) / "audit.json", result)
        print({k: len(v) if k == "missing_feature_files" else v for k, v in result.items()})
        if args.features and not result["ready_for_training"]:
            raise SystemExit(2)
    elif args.command == "gdc-manifest":
        from .acquisition import create_gdc_manifest
        create_gdc_manifest(args.data, args.output)
    elif args.command == "fetch-weights":
        from .acquisition import download_ctranspath
        download_ctranspath(args.output)
    elif args.command == "download":
        from .acquisition import download_slides
        download_slides(args.manifest, args.output, args.reserve_gb)
    elif args.command == "cluster":
        from .clustering import cluster_cohort
        cluster_cohort(args.data, args.clusters, args.seed)
    elif args.command == "reconcile":
        from .reconciliation import reconcile
        result = reconcile(args.release, args.cohorts, args.output)
        print({k: {field: v[field] for field in ("paper_patients", "prepared_patients", "status")}
               for k, v in result["cohorts"].items()})
    elif args.command == "prepare-suite":
        from .workflow import prepare_suite
        print(prepare_suite(args.cohorts, args.manifests, args.slides, args.checkpoint, args.config,
                            args.output, list(dict.fromkeys(args.studies)), list(dict.fromkeys(args.models)), args.epochs))
    elif args.command == "run-suite":
        from .workflow import run_suite
        run_suite(args.plan, args.stage)
    elif args.command == "summarize-suite":
        from .workflow import summarize_suite
        print(summarize_suite(args.plan))
    elif args.command == "extract":
        from .wsi import extract_features
        extract_features(args.data, args.slides, args.checkpoint, args.batch_size, args.device,
                         args.native_mpp, args.target_mpp, args.tissue_fraction)
    elif args.command in ("train", "cross-validate"):
        from .engine import run_training
        print(run_training(args.data, args.config, args.output, args.command == "cross-validate",
                           epochs=args.epochs, fold=getattr(args, "fold", None), resume=args.resume))
    elif args.command in ("predict", "explain"):
        inference(args)
    elif args.command == "overlay":
        import numpy as np
        from .wsi import overlay_scores
        root, name = Path(args.explanation), Path(args.slide).stem
        metadata = read_json(root / "explanation.json")
        slide = next((s for s in metadata["slides"] if s["name"].casefold() == name.casefold()), None)
        if slide is None:
            raise ValueError("Slide not present in explanation")
        name = slide["name"]
        spatial = read_json(root / f"{name}_spatial.json")
        scores = np.load(root / "attributions.npz")["patch_attribution"][0, slide["start"]:slide["end"]]
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        overlay_scores(args.slide, np.load(root / f"{name}_coordinates.npy"), scores,
                       spatial["footprint_level0"], args.output)
