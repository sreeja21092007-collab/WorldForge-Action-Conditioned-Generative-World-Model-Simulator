import { useCallback, useEffect, useRef, useState } from 'react';
import { Canvas, type ActiveKeys } from './components/Canvas';
import { KeyboardControls } from './components/KeyboardControls';
import { VideoStream } from './components/VideoStream';
import { type ConnectionState, WorldForgeWebRTCClient } from './services/webrtc';

const DEFAULT_SERVER_URL = 'http://localhost:8080';

export default function App() {
  const [serverUrl, setServerUrl] = useState(DEFAULT_SERVER_URL);
  const [status, setStatus] = useState<ConnectionState>('disconnected');
  const [detail, setDetail] = useState('Enter aiortc server URL and click Connect.');
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [activeAction, setActiveAction] = useState('IDLE');
  const [activeKeys, setActiveKeys] = useState<ActiveKeys>({
    w: false,
    a: false,
    s: false,
    d: false,
  });

  const clientRef = useRef<WorldForgeWebRTCClient | null>(null);

  const appendLog = useCallback((message: string) => {
    const ts = new Date().toLocaleTimeString();
    setLogs((prev) => [`[${ts}] ${message}`, ...prev].slice(0, 40));
  }, []);

  useEffect(() => {
    const client = new WorldForgeWebRTCClient(DEFAULT_SERVER_URL, {
      onStateChange: (nextState, nextDetail) => {
        setStatus(nextState);
        if (nextDetail) setDetail(nextDetail);
        if (nextState === 'disconnected' || nextState === 'error') {
          setStream(null);
        }
      },
      onStream: (remoteStream) => setStream(remoteStream),
      onLog: appendLog,
    });
    clientRef.current = client;
    return () => client.disconnect(false);
  }, [appendLog]);

  useEffect(() => {
    const updateKey = (event: KeyboardEvent, pressed: boolean) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) {
        return;
      }
      const key = event.key.toLowerCase();
      if (key === 'w' || key === 'a' || key === 's' || key === 'd') {
        event.preventDefault();
        setActiveKeys((prev) => (prev[key] === pressed ? prev : { ...prev, [key]: pressed }));
      }
    };

    const onDown = (e: KeyboardEvent) => updateKey(e, true);
    const onUp = (e: KeyboardEvent) => updateKey(e, false);
    const onBlur = () => setActiveKeys({ w: false, a: false, s: false, d: false });

    window.addEventListener('keydown', onDown);
    window.addEventListener('keyup', onUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onDown);
      window.removeEventListener('keyup', onUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  const handlePress = useCallback((key: keyof ActiveKeys, pressed: boolean) => {
    setActiveKeys((prev) => ({ ...prev, [key]: pressed }));
  }, []);

  const handleConnect = async () => {
    if (!clientRef.current) return;
    clientRef.current.setServerUrl(serverUrl);
    await clientRef.current.connect();
  };

  const handleDisconnect = () => {
    clientRef.current?.disconnect(true);
    appendLog('Client initiated disconnect.');
  };

  return (
    <div className="min-h-screen bg-[#090D14] text-[#E6ECF5] font-sans">
      <header className="border-b border-[#1E293B] px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-lg font-semibold tracking-tight">WorldForge</h1>
        <p className="text-xs font-mono text-[#94A3B8]">Week 1 · React Canvas & WebRTC Client</p>
      </header>

      <main className="max-w-7xl mx-auto p-6 space-y-6">
        <section className="border border-[#1E293B] bg-[#101622] p-4 flex flex-wrap items-center gap-3">
          <label htmlFor="webrtc-url" className="text-xs font-mono text-[#94A3B8]">
            Signaling Server
          </label>
          <input
            id="webrtc-url"
            type="url"
            value={serverUrl}
            onChange={(e) => setServerUrl(e.target.value)}
            className="flex-1 min-w-[220px] bg-[#090D14] border border-[#1E293B] px-3 py-2 text-xs font-mono text-[#E6ECF5] focus:outline-none focus:border-[#0EA5E9]"
          />
          {status === 'connected' || status === 'connecting' ? (
            <button
              type="button"
              onClick={handleDisconnect}
              className="px-4 py-2 text-xs font-medium bg-[#1E293B] hover:bg-[#334155] text-[#E6ECF5] border border-[#334155] cursor-pointer"
            >
              Disconnect
            </button>
          ) : (
            <button
              type="button"
              onClick={handleConnect}
              className="px-4 py-2 text-xs font-medium bg-[#0EA5E9] hover:bg-[#38BDF8] text-[#04111D] cursor-pointer"
            >
              Connect WebRTC
            </button>
          )}
        </section>

        {status === 'error' && (
          <div className="border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-xs font-mono text-rose-200">
            Connection error: {detail}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <section className="space-y-4">
            <div className="border border-[#1E293B] bg-[#101622]">
              <div className="px-4 py-2.5 border-b border-[#1E293B] flex items-center justify-between text-xs font-mono">
                <span>Interactive HTML Canvas</span>
                <span className="text-[#64748B]">640 × 360</span>
              </div>
              <div className="p-3">
                <Canvas activeKeys={activeKeys} onActionLabelChange={setActiveAction} />
              </div>
            </div>

            <KeyboardControls
              activeKeys={activeKeys}
              activeAction={activeAction}
              onPress={handlePress}
            />
          </section>

          <section className="space-y-4">
            <VideoStream stream={stream} status={status} detail={detail} />

            <div className="border border-[#1E293B] bg-[#101622]">
              <div className="px-4 py-2.5 border-b border-[#1E293B] text-xs font-mono text-[#E6ECF5]">
                Signaling Log
              </div>
              <div className="p-3 h-40 overflow-y-auto font-mono text-xs text-[#94A3B8] space-y-1">
                {logs.length === 0 ? (
                  <p className="text-[#64748B]">No events yet. Click Connect WebRTC to negotiate SDP.</p>
                ) : (
                  logs.map((entry, idx) => <p key={idx}>{entry}</p>)
                )}
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
