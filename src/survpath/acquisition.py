"""Public research asset acquisition with explicit provenance and no model execution."""
import csv
import json
import hashlib
import shutil
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from .data import write_json
from .tcga import sha256


def download_slides(manifest, destination, reserve_gb=50):
    """Resume public GDC downloads with storage preflight and full MD5 verification."""
    executable = shutil.which("gdc-client")
    if executable is None:
        raise RuntimeError("Install the official GDC Data Transfer Tool and put gdc-client on PATH")
    if reserve_gb < 0:
        raise ValueError("reserve_gb cannot be negative")
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with Path(manifest).open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    missing_bytes = 0
    for row in records:
        path = (root / row["id"] / row["filename"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest path escapes download directory")
        if not path.exists() or path.stat().st_size != int(row["size"]):
            missing_bytes += int(row["size"])
    available = shutil.disk_usage(root).free
    if available < missing_bytes + reserve_gb * 10**9:
        raise OSError(f"Need {missing_bytes / 1e9:.1f} GB plus {reserve_gb:g} GB reserve; "
                      f"only {available / 1e9:.1f} GB free at {root}")
    subprocess.run([executable, "download", "-m", str(Path(manifest).resolve()), "-d", str(root)], check=True)
    for row in records:
        path = root / row["id"] / row["filename"]
        if not path.is_file() or path.stat().st_size != int(row["size"]):
            raise ValueError(f"Incomplete slide: {path}")
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != row["md5"].lower():
            raise ValueError(f"Slide checksum mismatch: {path}")
    write_json(root / "download_verified.json", {"manifest_sha256": sha256(manifest),
               "files": len(records), "bytes": sum(int(r["size"]) for r in records), "md5_verified": True})


def create_gdc_manifest(cohort_dir, output):
    """Resolve the exact released slide filenames through the GDC files API."""
    with (Path(cohort_dir) / "slides.csv").open(encoding="utf-8") as stream:
        names = sorted({row["slide_id"] for row in csv.DictReader(stream)})
    resolved = {}
    requested_names = {name.casefold(): name for name in names}
    if len(requested_names) != len(names):
        raise ValueError("Ambiguous case-insensitive slide names")
    for start in range(0, len(names), 100):
        filters = {"op": "in", "content": {"field": "file_name", "value": names[start:start + 100]}}
        payload = {"filters": filters, "fields": "file_id,file_name,md5sum,file_size,state,access", "size": 1000}
        request = Request("https://api.gdc.cancer.gov/files", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "User-Agent": "survpath-course/0.2"})
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        for item in result["data"]["hits"]:
            name = requested_names.get(item["file_name"].casefold())
            if name is None:
                continue
            if name in resolved and resolved[name]["file_id"] != item["file_id"]:
                raise ValueError(f"Ambiguous GDC file match: {name}")
            if item.get("access") != "open":
                raise ValueError(f"Expected an open-access diagnostic slide: {name}")
            resolved[name] = item
    missing = sorted(set(names) - set(resolved))
    if missing:
        write_json(str(output) + ".missing.json", missing)
        raise ValueError(f"GDC could not resolve {len(missing)} exact slide names; see missing-file report")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["id", "filename", "md5", "size", "state"])
        for name in names:
            item = resolved[name]
            writer.writerow([item["file_id"], item["file_name"], item["md5sum"], item["file_size"], item["state"]])
    write_json(str(output) + ".json", {"endpoint": "https://api.gdc.cancer.gov/files", "files": len(names),
               "total_bytes": sum(resolved[n]["file_size"] for n in names), "manifest_sha256": sha256(output)})
    Path(str(output) + ".missing.json").unlink(missing_ok=True)


def download_ctranspath(output):
    """Download the checkpoint linked by the CTransPath authors; record its hash."""
    import gdown
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    result = gdown.download(id="1DoDx_70_TLj98gTf6YTXnu4tFhsFocDX", output=str(partial), quiet=False)
    if result is None or partial.stat().st_size < 10_000_000:
        raise RuntimeError("Checkpoint download failed or returned a web page; obtain the original file manually")
    partial.replace(destination)
    write_json(str(destination) + ".json", {
        "source": "https://drive.google.com/file/d/1DoDx_70_TLj98gTf6YTXnu4tFhsFocDX/view",
        "reference": "https://github.com/Xiyue-Wang/TransPath", "sha256": sha256(destination),
        "bytes": destination.stat().st_size})
