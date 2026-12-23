"""
WorldForge — Week 1 Python WebRTC Backend Entry Point
GitHub Branch: week1-webrtc

Runs an `aiohttp` signaling server exposing:
  GET  /health  -> service status and active peer count
  GET  /status  -> detailed active peer IDs and stream configuration
  POST /offer   -> SDP offer/answer exchange attaching SyntheticLoopVideoTrack

Usage:
    python -m server.main --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import logging

from aiohttp import web

from server.signaling import PeerSessionManager
from server.video_stream import DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("worldforge.webrtc")


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        response = web.Response(status=204)
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def create_app(width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT, fps: int = DEFAULT_FPS) -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    manager = PeerSessionManager(width=width, height=height, fps=fps)
    app["peer_manager"] = manager

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "service": "worldforge-week1-webrtc",
                "active_peers": manager.active_count,
                "stream": {"width": width, "height": height, "fps": fps},
            }
        )

    async def status(_request: web.Request) -> web.Response:
        return web.json_response(manager.snapshot())

    async def offer(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON request body."}, status=400)

        sdp = body.get("sdp", "")
        sdp_type = body.get("type", "")
        try:
            answer = await manager.handle_offer(sdp=sdp, sdp_type=sdp_type)
            return web.json_response(answer)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Error while negotiating WebRTC offer")
            return web.json_response({"error": f"Signaling failed: {exc}"}, status=500)

    async def on_shutdown(_app: web.Application) -> None:
        await manager.close_all()

    app.router.add_get("/health", health)
    app.router.add_get("/status", status)
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WorldForge Week 1 aiortc WebRTC server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(width=args.width, height=args.height, fps=args.fps)
    logger.info(
        "Starting WorldForge Week 1 WebRTC server on http://%s:%d (%dx%d @ %d fps)",
        args.host,
        args.port,
        args.width,
        args.height,
        args.fps,
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
