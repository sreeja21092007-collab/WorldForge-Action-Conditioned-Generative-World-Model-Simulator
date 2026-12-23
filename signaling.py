"""
WorldForge — Week 1 WebRTC Signaling & Peer Lifecycle Manager
GitHub Branch: week1-webrtc

Handles SDP offer/answer negotiation, ICE state monitoring, track attachment,
and graceful connection/disconnection cleanup for `aiortc.RTCPeerConnection`.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Dict, Set

from aiortc import RTCPeerConnection, RTCSessionDescription

from server.video_stream import DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, SyntheticLoopVideoTrack

logger = logging.getLogger(__name__)


class PeerSessionManager:
    """Tracks active WebRTC peer connections and cleans them up on disconnect."""

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._peers: Dict[str, RTCPeerConnection] = {}
        self._pcs: Set[RTCPeerConnection] = set()

    @property
    def active_count(self) -> int:
        return len(self._pcs)

    def snapshot(self) -> dict:
        return {
            "active_peers": len(self._pcs),
            "peer_ids": list(self._peers.keys()),
            "stream_config": {
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
            },
        }

    async def handle_offer(self, sdp: str, sdp_type: str = "offer") -> dict:
        """Accept a client SDP offer and return a complete SDP answer payload."""
        if not sdp or sdp_type != "offer":
            raise ValueError("Request body must contain a valid SDP 'offer'.")

        peer_id = f"wf-peer-{uuid.uuid4().hex[:8]}"
        pc = RTCPeerConnection()
        self._pcs.add(pc)
        self._peers[peer_id] = pc
        logger.info("[%s] PeerConnection created (active=%d)", peer_id, len(self._pcs))

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            logger.info("[%s] connectionState -> %s", peer_id, pc.connectionState)
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await self.close_peer(peer_id)

        @pc.on("iceconnectionstatechange")
        async def on_iceconnectionstatechange() -> None:
            logger.info("[%s] iceConnectionState -> %s", peer_id, pc.iceConnectionState)

        video_track = SyntheticLoopVideoTrack(
            width=self.width,
            height=self.height,
            fps=self.fps,
        )
        pc.addTrack(video_track)

        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await pc.setRemoteDescription(offer)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        # Wait briefly for non-trickle ICE candidate gathering to finish
        await self._wait_for_ice_gathering(pc, timeout=3.0)

        return {
            "peer_id": peer_id,
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "stream_config": {
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
            },
        }

    async def _wait_for_ice_gathering(self, pc: RTCPeerConnection, timeout: float = 3.0) -> None:
        if pc.iceGatheringState == "complete":
            return
        done = asyncio.Event()

        @pc.on("icegatheringstatechange")
        def on_gather() -> None:
            if pc.iceGatheringState == "complete":
                done.set()

        try:
            await asyncio.wait_for(done.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("ICE gathering reached %.1fs timeout; returning gathered candidates.", timeout)

    async def close_peer(self, peer_id: str) -> None:
        pc = self._peers.pop(peer_id, None)
        if pc is None:
            return
        self._pcs.discard(pc)
        if pc.connectionState != "closed":
            await pc.close()
        logger.info("[%s] PeerConnection closed (active=%d)", peer_id, len(self._pcs))

    async def close_all(self) -> None:
        """Gracefully close all open peer connections on server shutdown."""
        coros = [pc.close() for pc in list(self._pcs)]
        self._pcs.clear()
        self._peers.clear()
        if coros:
            await asyncio.gather(*coros, return_exceptions=True)
        logger.info("All WebRTC peer connections closed.")
