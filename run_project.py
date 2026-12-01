

import argparse
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from survpath.data import read_json, write_json
from survpath.engine import run_training
from survpath.tcga import RELEASE, audit_cohort, prepare_cohort, sha256


ROOT = Path(__file__).resolve().parent


def release_files(manifest, directory, download):
    base_url = f"https://raw.githubusercontent.com/mahmoodlab/SurvPath/{RELEASE}"
    for name, digest in manifest["files"].items():
        destination = directory / name
        if not destination.is_file():
            if not download:
                raise FileNotFoundError(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {name}", flush=True)
            temporary = None
            try:
                with urlopen(f"{base_url}/{name}", timeout=60) as response:
                    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                        temporary = Path(stream.name)
                        shutil.copyfileobj(response, stream)
                if sha256(temporary) != digest:
                    raise ValueError(f"GitHub download checksum mismatch: {name}")
                temporary.replace(destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if sha256(destination) != digest:
            raise ValueError(f"Release file checksum mismatch: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run fold 0 for one epoch")
    parser.add_argument("--release-dir", type=Path, help="Use a local copy of the pinned release CSVs")
    parser.add_argument("--output", type=Path, help="Use a new output directory")
    args = parser.parse_args()

    workspace = ROOT / "experiment-runs"
    output = args.output or workspace / ("coadread-quick" if args.quick else "coadread-five-fold")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Use a fresh output directory: {output}")

    manifest = read_json(ROOT / "data_sources.json")
    if manifest["commit"] != RELEASE:
        raise ValueError("Data manifest and importer disagree on the release")
    release = args.release_dir or workspace / "release"
    try:
        release_files(manifest, release, download=args.release_dir is None)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare GitHub release data: {error}\n")

    cohort = output / "coadread"
    print(prepare_cohort(release, "coadread", cohort), flush=True)
    audit = audit_cohort(cohort)
    write_json(output / "data-provenance.json", read_json(cohort / "manifest.json")["provenance"])
    print(f"Verified the released patient folds for {audit['patients']} patients.", flush=True)
    baseline = output / "rna-baseline"
    result = run_training(cohort, ROOT / "configs/cpu-rna.json", baseline,
                          cross_validate=not args.quick, epochs=1 if args.quick else None, fold=0 if args.quick else None)
    print(result)
    print(f"Training and validation outputs: {baseline.resolve()}")


if __name__ == "__main__":
    main()
