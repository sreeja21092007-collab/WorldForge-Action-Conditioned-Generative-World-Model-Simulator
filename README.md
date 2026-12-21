# WorldForge — `week1-webrtc`

**GitHub Branch:** `week1-webrtc`  
**Purpose:** Python `aiortc` backend providing SDP signaling and a continuous synthetic dummy video loop streamed over WebRTC to `week1-frontend`.

## Directory Layout

```
week1-webrtc/
├── server/
│   ├── main.py          # aiohttp HTTP server (/health, /status, /offer)
│   ├── signaling.py     # PeerSessionManager (SDP negotiation + disconnect cleanup)
│   └── video_stream.py  # SyntheticLoopVideoTrack (640x480 @ 24 fps)
├── requirements.txt
└── README.md
```

## Setup

```bash
cd week1-webrtc
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> On Linux, if `av` requires system libraries, install `ffmpeg` and `libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libswscale-dev libswresample-dev libavfilter-dev`.

## Run the Server

```bash
python -m server.main --host 0.0.0.0 --port 8080 --width 640 --height 480 --fps 24
```

## Verify Health Endpoint

```bash
curl http://localhost:8080/health
```

Expected response:
```json
{
  "status": "ok",
  "service": "worldforge-week1-webrtc",
  "active_peers": 0,
  "stream": { "width": 640, "height": 480, "fps": 24 }
}
```

## Signaling API Contract

- `POST /offer`
  - Request: `{ "sdp": "<client offer SDP>", "type": "offer" }`
  - Response: `{ "peer_id": "wf-peer-xxxxxxxx", "sdp": "<server answer SDP>", "type": "answer", "stream_config": { "width": 640, "height": 480, "fps": 24 } }`
- `GET /status` returns active peer IDs and stream configuration.
- `GET /health` returns server liveness and active peer count.

## Integration with `week1-frontend`

1. Keep this server running on `http://localhost:8080`.
2. Start `week1-frontend` (`npm run dev`).
3. Click **Connect** in the Video Stream panel using server URL `http://localhost:8080`.
