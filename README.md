# WorldForge — `week1-frontend`

**GitHub Branch:** `week1-frontend`  
**Purpose:** Interactive React + TypeScript interface containing an HTML Canvas environment, `W`/`A`/`S`/`D` keyboard input capture, active action readout, and WebRTC video stream client connected to `week1-webrtc`.

## Directory Layout

```
week1-frontend/
├── public/
│   └── favicon.svg
├── src/
│   ├── components/
│   │   ├── Canvas.tsx            # Local HTML Canvas gridworld environment
│   │   ├── KeyboardControls.tsx  # WASD capture + touch/pointer key buttons
│   │   └── VideoStream.tsx       # <video> sink + connection status display
│   ├── services/
│   │   └── webrtc.ts             # RTCPeerConnection + POST /offer signaling
│   ├── App.tsx
│   ├── main.tsx
│   └── index.css
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
└── README.md
```

## Setup & Run

```bash
cd week1-frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## Integrating with `week1-webrtc`

1. In a separate terminal, run `week1-webrtc`:
   ```bash
   cd ../week1-webrtc
   python -m server.main --host 0.0.0.0 --port 8080
   ```
2. In the browser UI, confirm the Signaling Server URL is `http://localhost:8080` and click **Connect WebRTC**.
3. Verify the status transitions `DISCONNECTED → CONNECTING → CONNECTED` and the continuous synthetic loop renders inside **WebRTC Video Stream**.
4. Hold `W`, `A`, `S`, `D` to confirm real-time action capture and canvas motion.

## Testing Checklist

- Keyboard focus handling: typing in the Signaling Server input does not trigger WASD actions.
- Window blur resets held keys so the canvas never gets stuck moving.
- Invalid or unreachable backend URL displays a clear error state and allows immediate retry.
- `npm run build` compiles with zero TypeScript errors.
