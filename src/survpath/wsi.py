"""Original tissue segmentation, spatial sampling, and frozen feature extraction."""
from pathlib import Path
import numpy as np
from .data import read_json, write_json
from .tcga import sha256


def tissue_mask(slide, thumbnail_size=2048, median_kernel=7, closing_kernel=4):
    import cv2
    image = np.asarray(slide.get_thumbnail((thumbnail_size, thumbnail_size)).convert("RGB"))
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    smooth = cv2.medianBlur(saturation, median_kernel)
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((closing_kernel, closing_kernel), np.uint8))


def patch_coordinates(slide, mask, native_mpp, target_mpp=0.5, patch_size=256, fraction=0.5):
    """Nonoverlapping grid in level-zero coordinates; reject mostly background patches."""
    import cv2
    width, height = slide.dimensions
    footprint = max(1, int(round(patch_size * target_mpp / native_mpp)))
    integral = cv2.integral((mask > 0).astype(np.uint8))
    scale_x, scale_y = mask.shape[1] / width, mask.shape[0] / height
    selected = []
    for y in range(0, height - footprint + 1, footprint):
        for x in range(0, width - footprint + 1, footprint):
            x0, y0 = int(x * scale_x), int(y * scale_y)
            x1 = min(mask.shape[1], max(x0 + 1, int(np.ceil((x + footprint) * scale_x))))
            y1 = min(mask.shape[0], max(y0 + 1, int(np.ceil((y + footprint) * scale_y))))
            amount = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
            if amount / ((x1 - x0) * (y1 - y0)) >= fraction:
                selected.append((x, y))
    return np.asarray(selected, dtype=np.int64).reshape(-1, 2), footprint


def extract_features(cohort_dir, slides_dir, checkpoint, batch_size=64, device="cuda", native_mpp_override=None,
                     target_mpp=0.5, tissue_fraction=0.5):
    import torch
    import openslide
    from PIL import Image
    from torchvision import transforms
    from .encoder import load_ctranspath
    if batch_size < 1 or not 0 < tissue_fraction <= 1 or target_mpp <= 0:
        raise ValueError("Invalid batch size or tissue fraction")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    root = Path(cohort_dir)
    manifest = read_json(root / "manifest.json")
    checkpoint_hash = sha256(checkpoint)
    model = load_ctranspath(checkpoint, device)
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                                    transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
    candidates = {}
    for path in Path(slides_dir).rglob("*.svs"):
        if path.stem.casefold() in candidates:
            raise ValueError(f"Duplicate slide filename: {path.name}")
        candidates[path.stem.casefold()] = path
    slide_names = list(dict.fromkeys(Path(f).stem for patient in manifest["patients"] for f in patient["features"]))
    absent = [name for name in slide_names if name.casefold() not in candidates]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} slides; first: {absent[0]}")
    for name in slide_names:
        target = root / "features" / f"{name}.npy"
        coordinates_file = root / "coordinates" / f"{name}.npy"
        metadata_file = root / "coordinates" / f"{name}.json"
        requested = {"checkpoint_sha256": checkpoint_hash, "target_mpp": target_mpp,
                     "tissue_fraction": tissue_fraction, "native_mpp_override": native_mpp_override,
                     "patch_size": 256, "encoder_input_size": 224}
        if target.exists() and coordinates_file.exists() and metadata_file.exists():
            saved = read_json(metadata_file)
            if any(saved.get(k) != value for k, value in requested.items()):
                raise ValueError(f"Existing features have different preprocessing: {name}")
            continue
        source_slide = candidates[name.casefold()]
        with openslide.OpenSlide(str(source_slide)) as slide:
            native = native_mpp_override if native_mpp_override is not None else slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
            if native is None:
                raise ValueError(f"Missing pixel size for {name}; supply a verified --native-mpp")
            native = float(native)
            if native <= 0 or native > target_mpp * 1.05:
                raise ValueError(f"Slide {name} does not support requested physical resolution")
            mask = tissue_mask(slide)
            coords, footprint = patch_coordinates(slide, mask, native, target_mpp, fraction=tissue_fraction)
            if not len(coords):
                raise ValueError(f"No tissue patches in {name}")
            desired_downsample = target_mpp / native
            level = max(i for i, downsample in enumerate(slide.level_downsamples) if downsample <= desired_downsample * 1.01)
            region_size = int(round(footprint / slide.level_downsamples[level]))
            target.parent.mkdir(parents=True, exist_ok=True)
            coordinates_file.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial.npy")
            output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(coords), 768))
            with torch.inference_mode():
                for start in range(0, len(coords), batch_size):
                    batch = []
                    for x, y in coords[start:start + batch_size]:
                        region = slide.read_region((int(x), int(y)), level, (region_size, region_size)).convert("RGB")
                        if region.size != (256, 256):
                            region = region.resize((256, 256), Image.Resampling.BILINEAR)
                        batch.append(transform(region))
                    features = model(torch.stack(batch).to(device)).cpu().numpy()
                    if features.shape[1] != 768 or not np.isfinite(features).all():
                        raise ValueError("Invalid CTransPath feature output")
                    output[start:start + len(batch)] = features
            output.flush()
            del output
            partial.replace(target)
            np.save(coordinates_file, coords)
            Image.fromarray(mask).save(root / "coordinates" / f"{name}_tissue.png")
            write_json(metadata_file, {**requested, "native_mpp": native, "level": level,
                       "footprint_level0": footprint, "patches": len(coords), "slide_filename": source_slide.name,
                       "slide_dimensions": list(slide.dimensions), "feature_shape": [len(coords), 768]})
        print(f"Extracted {name}: {len(coords)} patches", flush=True)


def overlay_scores(slide_path, coordinates, scores, footprint, output, thumbnail_size=2048):
    """Map patch attribution or attention back to a WSI thumbnail."""
    import openslide
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with openslide.OpenSlide(str(slide_path)) as slide:
        thumbnail = slide.get_thumbnail((thumbnail_size, thumbnail_size))
        width, height = slide.dimensions
        canvas = np.full((thumbnail.height, thumbnail.width), np.nan)
        for (x, y), score in zip(coordinates, scores):
            x0, x1 = int(x / width * thumbnail.width), int((x + footprint) / width * thumbnail.width)
            y0, y1 = int(y / height * thumbnail.height), int((y + footprint) / height * thumbnail.height)
            canvas[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)] = score
        fig, axis = plt.subplots(figsize=(10, 8), layout="constrained")
        axis.imshow(thumbnail)
        extent = float(np.max(np.abs(scores))) or 1
        colored = axis.imshow(canvas, cmap="coolwarm", vmin=-extent, vmax=extent, alpha=.55)
        axis.axis("off")
        fig.colorbar(colored, ax=axis, label="Patch attribution to risk")
        fig.savefig(output, dpi=180)
        plt.close(fig)
