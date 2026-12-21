"""
WorldForge — Week 1 Frame Preprocessing Pipeline
GitHub Branch: week1-dataset

Prepares extracted frames for the `week1-latent-encoding` PyTorch VAE encoder:
- Converts frames to RGB (3 channels)
- Resizes deterministically to target dimensions (default: 256x256, divisible by 8)
- Optionally writes normalized float32 `.npy` tensors scaled to [-1.0, 1.0]
- Emits `dataset/preprocessed/preprocess_manifest.json` describing every valid item

Usage:
    python preprocessing/preprocess_frames.py --target-size 256 --save-npy
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "dataset" / "frames"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "preprocessed"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "action_labels.json"


def _validate_target_size(size: int) -> int:
    if size <= 0 or size % 8 != 0:
        raise ValueError(f"Target size must be a positive multiple of 8 for VAE encoding, got {size}.")
    return size


def _preprocess_with_pillow(
    src_path: Path,
    dst_png: Path,
    dst_npy: Path | None,
    size: int,
) -> Tuple[int, int, str]:
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BICUBIC)
        rgb.save(dst_png, format="PNG")
        if dst_npy is not None:
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            # Scale to [-1, 1] as expected by Diffusers AutoencoderKL
            arr = arr * 2.0 - 1.0
            # Convert HWC -> CHW
            chw = np.transpose(arr, (2, 0, 1))
            np.save(dst_npy, chw)
    return size, size, "pillow_bicubic"


def _copy_if_already_sized(src_path: Path, dst_png: Path, size: int) -> Tuple[int, int, str]:
    """Minimal fallback when Pillow/NumPy are unavailable: validates PNG header."""
    data = src_path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 24:
        raise ValueError(f"Invalid PNG file: {src_path}")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width != size or height != size:
        raise RuntimeError(
            f"Frame {src_path.name} is {width}x{height}; install Pillow and NumPy "
            f"to resize to {size}x{size}: pip install -r requirements.txt"
        )
    dst_png.write_bytes(data)
    return width, height, "passthrough_validated"


def preprocess_dataset(
    input_dir: Path,
    output_dir: Path,
    metadata_path: Path,
    target_size: int = 256,
    save_npy: bool = False,
) -> dict:
    _validate_target_size(target_size)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. "
            "Run scripts/collect_dataset.py first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frames = metadata.get("frames", [])
    if not frames:
        raise ValueError(f"No frame records found in {metadata_path}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    has_pillow = True
    try:
        import numpy as np  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        has_pillow = False
        if save_npy:
            raise RuntimeError("NumPy and Pillow are required for --save-npy.")

    processed_entries: List[dict] = []
    skipped_entries: List[dict] = []

    for rec in frames:
        src_path = input_dir / rec["filename"]
        if not src_path.exists():
            skipped_entries.append({"frame_id": rec["frame_id"], "reason": "file_missing"})
            continue

        dst_png = output_dir / rec["filename"]
        dst_npy = output_dir / f"{Path(rec['filename']).stem}.npy" if save_npy else None

        try:
            if has_pillow:
                w, h, method = _preprocess_with_pillow(src_path, dst_png, dst_npy, target_size)
            else:
                w, h, method = _copy_if_already_sized(src_path, dst_png, target_size)
        except Exception as exc:
            skipped_entries.append({"frame_id": rec["frame_id"], "reason": str(exc)})
            continue

        processed_entries.append(
            {
                "frame_id": rec["frame_id"],
                "filename": dst_png.name,
                "png_path": str(dst_png.relative_to(PROJECT_ROOT)),
                "npy_path": str(dst_npy.relative_to(PROJECT_ROOT)) if dst_npy else None,
                "action_id": rec["action_id"],
                "action_name": rec["action_name"],
                "key": rec["key"],
                "timestamp_sec": rec["timestamp_sec"],
                "shape_chw": [3, h, w],
                "value_range": [-1.0, 1.0],
                "method": method,
            }
        )

    manifest = {
        "schema_version": "1.0.0",
        "project": "WorldForge",
        "branch": "week1-dataset",
        "compatible_downstream": "week1-latent-encoding",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_size": [target_size, target_size],
        "channels": 3,
        "normalization": "x_norm = (x_uint8 / 255.0) * 2.0 - 1.0  # [-1.0, 1.0]",
        "processed_count": len(processed_entries),
        "skipped_count": len(skipped_entries),
        "items": processed_entries,
        "skipped": skipped_entries,
    }

    manifest_path = output_dir / "preprocess_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess WorldForge frames for VAE encoding")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--target-size", type=int, default=256)
    parser.add_argument("--save-npy", action="store_true", help="Also export CHW float32 .npy tensors")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        metadata_path=args.metadata_path,
        target_size=args.target_size,
        save_npy=args.save_npy,
    )
    print(
        f"[week1-dataset] Preprocessed {manifest['processed_count']} frames "
        f"(skipped: {manifest['skipped_count']}) -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
