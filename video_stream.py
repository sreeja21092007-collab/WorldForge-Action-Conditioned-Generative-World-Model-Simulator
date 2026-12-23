"""
WorldForge — Week 1 Dummy Video Stream Track
GitHub Branch: week1-webrtc

Generates a continuous, deterministic synthetic RGB video loop (640x480 @ 24 fps)
for WebRTC loopback validation with `week1-frontend`.

Week 1 Scope: Dummy loop video stream only. Does NOT run Diffusion Transformer
inference or accept action-conditioned frame generation requests.
"""

from __future__ import annotations

import asyncio
import math
import time
from fractions import Fraction
from typing import Tuple

import av
import numpy as np
from aiortc import VideoStreamTrack

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 24


class SyntheticLoopVideoTrack(VideoStreamTrack):
    """Custom aiortc VideoStreamTrack emitting an animated test-pattern frame loop."""

    kind = "video"

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
    ) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.frame_interval = 1.0 / self.fps
        self.frame_index = 0
        self.start_time = time.monotonic()
        self._last_frame_time = 0.0

        # Precompute normalized X/Y coordinate grids for fast per-frame rendering
        self._xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        self._ys = np.arange(height, dtype=np.float32)[:, None]

    async def recv(self) -> av.VideoFrame:
        """Return the next timed VideoFrame for aiortc RTP encoding."""
        now = time.monotonic()
        target_delay = self.frame_interval - (now - self._last_frame_time)
        if target_delay > 0:
            await asyncio.sleep(target_delay)

        pts, time_base = await self.next_timestamp()
        rgb = self._render_frame(self.frame_index, time.monotonic() - self.start_time)

        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = time_base if isinstance(time_base, Fraction) else Fraction(1, 90000)

        self.frame_index += 1
        self._last_frame_time = time.monotonic()
        return frame

    def _render_frame(self, idx: int, elapsed_sec: float) -> np.ndarray:
        """Draw a smooth scrolling perspective grid + scan bar + frame pulse."""
        h, w = self.height, self.width
        horizon = h // 2
        img = np.zeros((h, w, 3), dtype=np.uint8)

        # Upper backdrop gradient
        sky_grad = np.linspace(10, 26, horizon, dtype=np.uint8)[:, None]
        img[:horizon, :, 0] = sky_grad
        img[:horizon, :, 1] = sky_grad + 6
        img[:horizon, :, 2] = sky_grad + 20

        # Moving floor perspective grid
        scroll_z = elapsed_sec * 1.6
        pan_x = math.sin(elapsed_sec * 0.7) * 0.35

        floor_y = self._ys[horizon:, :] - horizon
        dy = np.maximum(floor_y / max(h - horizon, 1), 0.03)
        world_z = (1.15 / dy) + scroll_z
        world_x = ((self._xs - pan_x) / dy)

        grid_x = np.abs((world_x % 1.0) - 0.5) < 0.04
        grid_z = np.abs((world_z % 1.0) - 0.5) < 0.04
        grid_mask = grid_x | grid_z

        floor = img[horizon:, :, :]
        checker = ((np.floor(world_x).astype(np.int32) + np.floor(world_z).astype(np.int32)) & 1)
        floor[:, :, 0] = np.where(checker == 0, 18, 12)
        floor[:, :, 1] = np.where(checker == 0, 25, 18)
        floor[:, :, 2] = np.where(checker == 0, 38, 28)

        floor[:, :, 0] = np.where(grid_mask, 24, floor[:, :, 0])
        floor[:, :, 1] = np.where(grid_mask, 148, floor[:, :, 1])
        floor[:, :, 2] = np.where(grid_mask, 212, floor[:, :, 2])

        # Horizon line
        img[horizon - 1 : horizon + 1, :, :] = (14, 165, 233)

        # Sweeping beacon marker proving live continuous frames
        cx = int(((math.sin(elapsed_sec * 1.4) + 1.0) * 0.5) * (w - 80)) + 40
        cy = horizon - 38
        img[max(0, cy - 14) : min(h, cy + 14), max(0, cx - 14) : min(w, cx + 14)] = (56, 189, 248)
        img[max(0, cy - 8) : min(h, cy + 8), max(0, cx - 8) : min(w, cx + 8)] = (9, 13, 20)

        # Bottom binary frame-counter bar (12-bit visual heartbeat)
        bar_y0, bar_y1 = h - 18, h - 8
        for bit in range(12):
            bx0 = 16 + bit * 18
            bx1 = bx0 + 12
            is_on = bool((idx >> bit) & 1)
            color: Tuple[int, int, int] = (14, 165, 233) if is_on else (30, 41, 59)
            img[bar_y0:bar_y1, bx0:bx1] = color

        # Top-right frame cadence strip
        sweep_x = (idx * 8) % max(w - 64, 1)
        img[12:18, 16 : w - 16] = (24, 34, 52)
        img[12:18, 16 + sweep_x : 16 + sweep_x + 48] = (14, 165, 233)

        return img
