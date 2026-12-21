"""
WorldForge — Week 1 Dataset Collection & Frame Extraction
GitHub Branch: week1-dataset

Collects a small action-labeled synthetic navigation dataset (24 RGB PNG frames
covering IDLE, MOVE_FORWARD, TURN_LEFT, MOVE_BACKWARD, TURN_RIGHT) OR extracts
frames from a real MP4/AVI/MOV video file paired with an optional action CSV/JSON.

Zero-dependency fallback: when OpenCV/Pillow are not installed, synthetic PNG
frames are generated directly with Python's built-in `zlib` and `struct` modules
so this script runs cleanly in minimal environments.

Usage:
    # Generate sample synthetic dataset (default)
    python scripts/collect_dataset.py --mode synthetic --num-frames 24

    # Extract frames from a real video file
    python scripts/collect_dataset.py --mode video --video dataset/raw/session_01.mp4 --every-n 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "dataset" / "frames"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "action_labels.json"


ACTION_MAP: Dict[str, Tuple[int, str]] = {
    "IDLE": (0, "NONE"),
    "MOVE_FORWARD": (1, "W"),
    "TURN_LEFT": (2, "A"),
    "MOVE_BACKWARD": (3, "S"),
    "TURN_RIGHT": (4, "D"),
}


@dataclass
class FrameRecord:
    frame_id: str
    filename: str
    frame_index: int
    timestamp_sec: float
    action_id: int
    action_name: str
    key: str
    width: int
    height: int
    source: str
    episode_id: str


def _write_png_rgb(path: Path, width: int, height: int, rgb_bytes: bytes) -> None:
    """Pure-stdlib RGB PNG writer (no Pillow or OpenCV required)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    stride = width * 3
    raw_scanlines = bytearray()
    for y in range(height):
        raw_scanlines.append(0)  # Filter type 0 (None)
        raw_scanlines.extend(rgb_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_scanlines), level=6)
    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_data)


def _render_warehouse_frame(
    width: int,
    height: int,
    agent_x: float,
    agent_z: float,
    heading_deg: float,
    action_id: int,
) -> bytes:
    """Render a deterministic synthetic aisle-grid frame for Week 1 testing."""
    buf = bytearray(width * height * 3)
    horizon = height // 2
    yaw_offset = math.sin(math.radians(heading_deg)) * 0.25

    action_tint = {
        0: (100, 116, 139),  # IDLE - slate
        1: (14, 165, 233),   # W - cyan
        2: (56, 189, 248),   # A - sky
        3: (245, 158, 11),   # S - amber
        4: (59, 130, 246),   # D - cobalt
    }.get(action_id, (14, 165, 233))

    for y in range(height):
        for x in range(width):
            nx = (x / max(width - 1, 1)) * 2.0 - 1.0 - yaw_offset
            idx = (y * width + x) * 3

            if y < horizon:
                # Upper ceiling / ambient backdrop with perspective ribs
                depth_factor = y / max(horizon, 1)
                rib = 1 if abs(((nx * 6.0) % 1.0) - 0.5) < 0.04 else 0
                base_r = int(10 + 18 * depth_factor + rib * 16)
                base_g = int(15 + 24 * depth_factor + rib * 22)
                base_b = int(26 + 38 * depth_factor + rib * 34)
                buf[idx] = min(base_r, 255)
                buf[idx + 1] = min(base_g, 255)
                buf[idx + 2] = min(base_b, 255)
            else:
                # Perspective floor grid shifting with agent position
                dy = max((y - horizon) / max(height - horizon, 1), 0.02)
                world_z = (1.2 / dy) + agent_z * 1.4
                world_x = (nx / dy) + agent_x * 1.2

                grid_x = abs((world_x % 1.0) - 0.5)
                grid_z = abs((world_z % 1.0) - 0.5)
                is_line = grid_x < 0.045 or grid_z < 0.045

                if is_line:
                    fade = min(1.0, dy * 1.45)
                    buf[idx] = int(18 + action_tint[0] * fade * 0.55)
                    buf[idx + 1] = int(26 + action_tint[1] * fade * 0.55)
                    buf[idx + 2] = int(42 + action_tint[2] * fade * 0.65)
                else:
                    checker = (int(math.floor(world_x)) + int(math.floor(world_z))) & 1
                    shade = 22 if checker == 0 else 15
                    buf[idx] = shade
                    buf[idx + 1] = shade + 6
                    buf[idx + 2] = shade + 14

            # Subtle horizon alignment marker
            if abs(y - horizon) <= 1:
                buf[idx] = int(action_tint[0] * 0.65)
                buf[idx + 1] = int(action_tint[1] * 0.65)
                buf[idx + 2] = int(action_tint[2] * 0.65)

            # Action corner indicator bar (top-left) for quick visual verification
            if 6 <= y < 14 and 6 <= x < 28:
                buf[idx] = action_tint[0]
                buf[idx + 1] = action_tint[1]
                buf[idx + 2] = action_tint[2]

    return bytes(buf)


def generate_synthetic_dataset(
    output_dir: Path,
    metadata_path: Path,
    num_frames: int = 24,
    width: int = 256,
    height: int = 256,
    fps: float = 12.0,
) -> dict:
    """Generate a reproducible synthetic action-labeled frame sequence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence = [
        "IDLE", "IDLE",
        "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD",
        "TURN_LEFT", "TURN_LEFT", "TURN_LEFT",
        "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD",
        "TURN_RIGHT", "TURN_RIGHT", "TURN_RIGHT", "TURN_RIGHT",
        "MOVE_FORWARD", "MOVE_FORWARD",
        "MOVE_BACKWARD", "MOVE_BACKWARD", "MOVE_BACKWARD",
        "IDLE", "TURN_LEFT", "MOVE_FORWARD",
    ]

    agent_x, agent_z, heading_deg = 0.0, 0.0, 0.0
    records: List[FrameRecord] = []

    for idx in range(num_frames):
        action_name = sequence[idx % len(sequence)]
        action_id, key = ACTION_MAP[action_name]

        if action_name == "MOVE_FORWARD":
            agent_z += 0.35 * math.cos(math.radians(heading_deg))
            agent_x += 0.35 * math.sin(math.radians(heading_deg))
        elif action_name == "MOVE_BACKWARD":
            agent_z -= 0.35 * math.cos(math.radians(heading_deg))
            agent_x -= 0.35 * math.sin(math.radians(heading_deg))
        elif action_name == "TURN_LEFT":
            heading_deg -= 12.0
        elif action_name == "TURN_RIGHT":
            heading_deg += 12.0

        filename = f"frame_{idx:04d}_{key.lower()}.png"
        rgb = _render_warehouse_frame(width, height, agent_x, agent_z, heading_deg, action_id)
        _write_png_rgb(output_dir / filename, width, height, rgb)

        records.append(
            FrameRecord(
                frame_id=f"wf_ep001_{idx:04d}",
                filename=filename,
                frame_index=idx,
                timestamp_sec=round(idx / fps, 4),
                action_id=action_id,
                action_name=action_name,
                key=key,
                width=width,
                height=height,
                source="synthetic_aisle_grid",
                episode_id="ep_001",
            )
        )

    payload = _build_metadata_payload(records, fps=fps, width=width, height=height, mode="synthetic")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_external_actions(actions_file: Optional[Path]) -> Dict[int, str]:
    """Load optional per-frame action labels from CSV (frame_index,action_name) or JSON."""
    if actions_file is None or not actions_file.exists():
        return {}
    if actions_file.suffix.lower() == ".json":
        raw = json.loads(actions_file.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {int(item["frame_index"]): str(item["action_name"]).upper() for item in raw}
        if isinstance(raw, dict):
            return {int(k): str(v).upper() for k, v in raw.items()}
    mapping: Dict[int, str] = {}
    with actions_file.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mapping[int(row["frame_index"])] = row["action_name"].strip().upper()
    return mapping


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    metadata_path: Path,
    every_n: int = 5,
    max_frames: int = 120,
    actions_file: Optional[Path] = None,
) -> dict:
    """Extract frames from a real MP4/AVI/MOV video using OpenCV."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (opencv-python) is required for --mode video. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video stream: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    action_overrides = _load_external_actions(actions_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[FrameRecord] = []

    raw_idx = 0
    saved_idx = 0
    try:
        while saved_idx < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if raw_idx % every_n == 0:
                height, width = frame_bgr.shape[:2]
                action_name = action_overrides.get(raw_idx, "IDLE")
                if action_name not in ACTION_MAP:
                    action_name = "IDLE"
                action_id, key = ACTION_MAP[action_name]
                filename = f"frame_{saved_idx:04d}_{key.lower()}.png"
                cv2.imwrite(str(output_dir / filename), frame_bgr)
                records.append(
                    FrameRecord(
                        frame_id=f"wf_{video_path.stem}_{saved_idx:04d}",
                        filename=filename,
                        frame_index=raw_idx,
                        timestamp_sec=round(raw_idx / fps, 4),
                        action_id=action_id,
                        action_name=action_name,
                        key=key,
                        width=width,
                        height=height,
                        source=video_path.name,
                        episode_id=video_path.stem,
                    )
                )
                saved_idx += 1
            raw_idx += 1
    finally:
        cap.release()

    w = records[0].width if records else 0
    h = records[0].height if records else 0
    payload = _build_metadata_payload(records, fps=fps, width=w, height=h, mode="video")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _build_metadata_payload(
    records: List[FrameRecord],
    fps: float,
    width: int,
    height: int,
    mode: str,
) -> dict:
    action_counts: Dict[str, int] = {name: 0 for name in ACTION_MAP}
    for rec in records:
        action_counts[rec.action_name] = action_counts.get(rec.action_name, 0) + 1

    return {
        "schema_version": "1.0.0",
        "project": "WorldForge",
        "branch": "week1-dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection_mode": mode,
        "resolution": {"width": width, "height": height, "channels": 3},
        "source_fps": fps,
        "total_frames": len(records),
        "action_vocabulary": {
            str(aid): {"name": name, "key": key}
            for name, (aid, key) in ACTION_MAP.items()
        },
        "action_distribution": action_counts,
        "frames": [asdict(rec) for rec in records],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WorldForge Week 1 dataset collector")
    parser.add_argument("--mode", choices=["synthetic", "video"], default="synthetic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--num-frames", type=int, default=24)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--video", type=Path, default=None, help="Input video path for --mode video")
    parser.add_argument("--actions-file", type=Path, default=None, help="Optional CSV/JSON action annotations")
    parser.add_argument("--every-n", type=int, default=5, help="Extract 1 frame every N frames")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum extracted frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "synthetic":
        payload = generate_synthetic_dataset(
            output_dir=args.output_dir,
            metadata_path=args.metadata_path,
            num_frames=args.num_frames,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    else:
        if args.video is None:
            raise ValueError("--video is required when --mode video is selected.")
        payload = extract_video_frames(
            video_path=args.video,
            output_dir=args.output_dir,
            metadata_path=args.metadata_path,
            every_n=max(1, args.every_n),
            max_frames=max(1, args.max_frames),
            actions_file=args.actions_file,
        )

    print(
        f"[week1-dataset] Saved {payload['total_frames']} frames to {args.output_dir} "
        f"and metadata to {args.metadata_path}"
    )


if __name__ == "__main__":
    main()
