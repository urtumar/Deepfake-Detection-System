import bgd from "./bgd.png";
import React, { useState, useRef, useEffect, useCallback } from "react";
import { BrowserRouter, Routes, Route, Link } from "react-router-dom";

/* ─────────────────────────────────────────────
   SHARED LAYOUT
───────────────────────────────────────────── */
function Header() {
  return (
    <div className="w-full bg-gray-900 text-white p-4 relative flex items-center justify-center">
      <Link to="/" className="absolute left-6 bg-blue-600 px-4 py-2 rounded-lg text-sm hover:bg-blue-700 transition">
        🏠 Home
      </Link>
      <span className="font-bold text-lg">Deepfake Detection System</span>
    </div>
  );
}

const BackgroundWrapper = ({ children }) => (
  <div style={{
    minHeight: "100vh",
    backgroundImage: `linear-gradient(rgba(8,12,28,0.82), rgba(8,12,28,0.82)), url(${bgd})`,
    backgroundSize: "cover", backgroundPosition: "center", backgroundRepeat: "no-repeat",
  }}>
    {children}
  </div>
);

function formatLivePrediction(data) {
  if (data.no_face || data.status === "NoFaceDetected") return "NO FACE DETECTED";
  if (data.confidence === undefined || data.confidence === null) return data.prediction || "-";
  return `${data.prediction} | ${data.confidence}%`;
}

/* ─────────────────────────────────────────────
   CONFIDENCE GAUGE  (animated SVG radial arc)
───────────────────────────────────────────── */
function ConfidenceGauge({ confidence, prediction }) {
  const [displayed, setDisplayed] = useState(0);

  useEffect(() => {
    setDisplayed(0);
    let start = null;
    const duration = 1000;
    const animate = (ts) => {
      if (!start) start = ts;
      const p = Math.min((ts - start) / duration, 1);
      const ease = 1 - Math.pow(1 - p, 3);
      setDisplayed(Math.round(ease * confidence));
      if (p < 1) requestAnimationFrame(animate);
    };
    requestAnimationFrame(animate);
  }, [confidence]);

  const R = 52, CX = 64, CY = 68;
  const circ = 2 * Math.PI * R;
  const arcSpan = circ * (240 / 360);
  const filled  = arcSpan * (displayed / 100);

  const color = prediction === "FAKE" ? "#ef4444"
    : prediction === "REAL"           ? "#22c55e"
    : "#f59e0b";

  return (
    <div style={{ position: "relative", width: 128, height: 120, flexShrink: 0 }}>
      <svg width="128" height="120" viewBox="0 0 128 128">
        {/* Track arc */}
        <circle cx={CX} cy={CY} r={R} fill="none"
          stroke="rgba(255,255,255,0.07)" strokeWidth="9"
          strokeDasharray={`${arcSpan} ${circ}`}
          strokeLinecap="round" transform="rotate(150,64,68)" />
        {/* Filled arc */}
        <circle cx={CX} cy={CY} r={R} fill="none"
          stroke={color} strokeWidth="9"
          strokeDasharray={`${filled} ${circ}`}
          strokeLinecap="round" transform="rotate(150,64,68)"
          style={{ filter: `drop-shadow(0 0 8px ${color}99)`, transition: "stroke-dasharray 0.03s linear" }} />
      </svg>
      <div style={{
        position: "absolute", inset: 0,
        display: "flex", flexDirection: "column",
        alignItems: "center", justifyContent: "center", paddingBottom: "12px",
      }}>
        <span style={{ color, fontSize: "26px", fontWeight: "800", lineHeight: 1, fontFamily: "monospace" }}>
          {displayed}
        </span>
        <span style={{ color: "#475569", fontSize: "9px", letterSpacing: "0.1em", marginTop: "1px" }}>% CONF</span>
      </div>
    </div>
  );
}

/* ─────────────────────────────────────────────
   ANIMATED PREDICTION LABEL  (typewriter)
───────────────────────────────────────────── */
function AnimatedLabel({ prediction }) {
  const [shown, setShown] = useState("");

  useEffect(() => {
    setShown("");
    let i = 0;
    const id = setInterval(() => {
      i++;
      setShown(prediction.slice(0, i));
      if (i >= prediction.length) clearInterval(id);
    }, 55);
    return () => clearInterval(id);
  }, [prediction]);

  const color = prediction === "FAKE" ? "#ef4444"
    : prediction === "REAL"           ? "#22c55e"
    : "#f59e0b";

  return (
    <div style={{ lineHeight: 1 }}>
      <span style={{
        color, fontSize: "30px", fontWeight: "900",
        letterSpacing: "0.04em", fontFamily: "monospace",
        textShadow: `0 0 24px ${color}55`,
      }}>
        {shown}
        {shown.length < prediction.length && (
          <span style={{ color, opacity: 0.8 }}>|</span>
        )}
      </span>
    </div>
  );
}

/* ─────────────────────────────────────────────
   TOP-3 SUSPICIOUS FRAMES
───────────────────────────────────────────── */
function Top3Frames({ frames }) {
  if (!frames || frames.length === 0) return null;

  const labels = ["Most Suspicious", "2nd Highest", "3rd Highest"];
  const badges = ["🥇", "🥈", "🥉"];
  const borderColors = [
    "rgba(239,68,68,0.5)", "rgba(245,158,11,0.3)", "rgba(100,116,139,0.25)"
  ];

  return (
    <div>
      <p style={{
        color: "#334155", fontSize: "10px", letterSpacing: "0.12em",
        textTransform: "uppercase", marginBottom: "10px",
      }}>
        Evidence Frames
      </p>
      <div style={{ display: "flex", gap: "8px" }}>
        {frames.map((f, i) => (
          <div key={i} style={{
            flex: 1, borderRadius: "10px", overflow: "hidden",
            border: `1px solid ${borderColors[i]}`,
            background: "rgba(0,0,0,0.35)",
          }}>
            <div style={{ position: "relative" }}>
              <img
                src={`data:image/jpeg;base64,${f.thumbnail}`}
                alt={`Frame ${f.frame_index + 1}`}
                style={{ width: "100%", display: "block", aspectRatio: "1" }}
              />
              {/* Rank badge overlay */}
              <span style={{
                position: "absolute", top: "5px", left: "5px",
                fontSize: "14px", lineHeight: 1,
              }}>{badges[i]}</span>
            </div>
            <div style={{ padding: "6px 8px" }}>
              <p style={{ color: "#64748b", fontSize: "9px", margin: "0 0 2px", letterSpacing: "0.05em" }}>
                {labels[i]}
              </p>
              <p style={{
                color: f.score >= 50 ? "#ef4444" : "#22c55e",
                fontSize: "12px", fontWeight: "700", margin: "0 0 1px", fontFamily: "monospace",
              }}>
                {f.score}%
              </p>
              <p style={{ color: "#1e293b", fontSize: "9px", margin: 0 }}>
                Frame #{f.frame_index + 1}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ─────────────────────────────────────────────
   DASHBOARD
───────────────────────────────────────────── */
function Dashboard() {
  return (
    <BackgroundWrapper>
      <div className="min-h-screen flex flex-col items-center justify-center">
        <h1 className="text-3xl font-bold mb-10 text-white">Deepfake Detection System</h1>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          <Link to="/upload" className="p-6 rounded-2xl bg-white/60 backdrop-blur-lg text-gray-900 font-semibold shadow-2xl border border-blue-400/40 transform transition-all duration-300 hover:scale-105 text-center">
            <span className="text-blue-500 mr-2 text-xl">📁</span>Upload Video
          </Link>
          <Link to="/webcam" className="p-6 rounded-2xl bg-white/60 backdrop-blur-lg text-gray-900 font-semibold shadow-2xl border border-green-400/40 transform transition-all duration-300 hover:scale-105 text-center">
            <span className="text-green-500 mr-2 text-xl">📷</span>Live Webcam
          </Link>
          <Link to="/screen" className="p-6 rounded-2xl bg-white/60 backdrop-blur-lg text-gray-900 font-semibold shadow-2xl border border-purple-400/40 transform transition-all duration-300 hover:scale-105 text-center">
            <span className="text-purple-500 mr-2 text-xl">💻</span>Video Call Monitor
          </Link>
        </div>
      </div>
    </BackgroundWrapper>
  );
}

/* ─────────────────────────────────────────────
   UPLOAD PAGE
───────────────────────────────────────────── */
function Upload() {
  const [file, setFile]                 = useState(null);
  const [result, setResult]             = useState(null);
  const [loading, setLoading]           = useState(false);
  const [heatmapVideo, setHeatmapVideo] = useState(null);
  const [top3, setTop3]                 = useState(null);
  const [stage, setStage]               = useState("");
  const [uploadPct, setUploadPct]       = useState(0);
  const [dragOver, setDragOver]         = useState(false);
  const xhrRef       = useRef(null);
  const fileInputRef = useRef(null);

  const processFile = (f) => {
    if (!f || !f.type.startsWith("video/")) return;
    setFile(f); setResult(null); setHeatmapVideo(null); setTop3(null); setStage("");
  };

  const uploadVideo = () => {
    if (!file) return;
    const fd = new FormData();
    fd.append("video", file);
    setLoading(true); setResult(null); setHeatmapVideo(null);
    setTop3(null); setUploadPct(0); setStage("uploading");

    const xhr = new XMLHttpRequest();
    xhrRef.current = xhr;

    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        setUploadPct(pct);
        if (pct === 100) setStage("analyzing");
      }
    });

    xhr.addEventListener("load", () => {
      setStage("done");
      try {
        const data = JSON.parse(xhr.responseText);
        if (data.error) {
          setResult({ error: data.error });
        } else {
          setResult({
            prediction : data.prediction,
            confidence : data.confidence,
            probability: data.probability,
            noFace     : data.no_face,
            message    : data.message,
          });
          if (data.top3_frames)   setTop3(data.top3_frames);
          if (data.heatmap_video) {
            try {
              const bin  = atob(data.heatmap_video);
              const bytes= new Uint8Array(bin.length);
              for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
              setHeatmapVideo(URL.createObjectURL(new Blob([bytes], { type: "video/mp4" })));
            } catch (err) {
              console.error("Failed to decode heatmap video:", err);
              setHeatmapVideo(null);
            }
          } else {
            console.warn("No heatmap_video in response");
            setHeatmapVideo(null);
          }
        }
      } catch { setResult({ error: "Invalid server response" }); }
      setLoading(false); xhrRef.current = null;
    });

    xhr.addEventListener("error", () => { setResult({ error: "Network error" }); setLoading(false); setStage("done"); });
    xhr.addEventListener("abort", () => { setLoading(false); setStage(""); setUploadPct(0); });
    xhr.open("POST", "http://127.0.0.1:5000/upload");
    xhr.send(fd);
  };

  const cancelUpload = () => xhrRef.current?.abort();
  useEffect(() => () => { if (heatmapVideo) URL.revokeObjectURL(heatmapVideo); }, [heatmapVideo]);

  const stageLabel = stage === "uploading"
    ? `Uploading… ${uploadPct}%`
    : "Analysing · Building Grad-CAM…";

  return (
    <BackgroundWrapper>
      <Header />

      <div style={{ height: "calc(100vh - 64px)", display: "flex" }}>

        {/* ══════════ LEFT PANEL ══════════ */}
        <div style={{
          width: "400px", minWidth: "400px", overflowY: "auto",
          background: "rgba(6,10,22,0.92)",
          borderRight: "1px solid rgba(255,255,255,0.06)",
          display: "flex", flexDirection: "column", padding: "26px 22px", gap: "16px",
        }}>

          {/* Title */}
          <div>
            <p style={{ color: "#334155", fontSize: "10px", letterSpacing: "0.14em", textTransform: "uppercase", margin: "0 0 4px" }}>
              Analysis Console
            </p>
            <h2 style={{ color: "#e2e8f0", fontSize: "20px", fontWeight: "700", margin: 0 }}>
              Upload Video
            </h2>
          </div>

          {/* Drop zone */}
          <div
            onClick={() => !loading && fileInputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => { e.preventDefault(); setDragOver(false); processFile(e.dataTransfer.files[0]); }}
            style={{
              border: `2px dashed ${dragOver ? "#3b82f6" : file ? "#22c55e" : "rgba(255,255,255,0.10)"}`,
              borderRadius: "12px", padding: "20px 14px", textAlign: "center",
              cursor: loading ? "not-allowed" : "pointer",
              background: dragOver ? "rgba(59,130,246,0.05)" : file ? "rgba(34,197,94,0.04)" : "transparent",
              transition: "all 0.2s",
            }}
          >
            <div style={{ fontSize: "26px", marginBottom: "5px" }}>{file ? "🎬" : "📂"}</div>
            {file ? (
              <>
                <p style={{ color: "#22c55e", fontSize: "12px", fontWeight: "600", margin: "0 0 2px" }}>{file.name}</p>
                <p style={{ color: "#334155", fontSize: "11px", margin: 0 }}>
                  {(file.size / 1024 / 1024).toFixed(1)} MB · Click to change
                </p>
              </>
            ) : (
              <>
                <p style={{ color: "#64748b", fontSize: "12px", margin: "0 0 2px" }}>Drop video here</p>
                <p style={{ color: "#1e293b", fontSize: "10px", margin: 0 }}>MP4, MOV, AVI</p>
              </>
            )}
          </div>
          <input ref={fileInputRef} type="file" accept="video/*" style={{ display: "none" }}
            onChange={(e) => processFile(e.target.files[0])} />

          {/* Action buttons */}
          <div style={{ display: "flex", gap: "8px" }}>
            <button onClick={uploadVideo} disabled={loading || !file} style={{
              flex: 1, padding: "11px", borderRadius: "10px", border: "none",
              background: loading || !file ? "rgba(37,99,235,0.25)" : "#2563eb",
              color: loading || !file ? "#475569" : "#fff",
              fontWeight: "600", fontSize: "13px",
              cursor: loading || !file ? "not-allowed" : "pointer",
            }}>
              {loading ? "Analysing…" : "Analyse Video"}
            </button>
            {loading && (
              <button onClick={cancelUpload} style={{
                padding: "11px 14px", borderRadius: "10px",
                border: "1px solid rgba(255,255,255,0.07)",
                background: "transparent", color: "#475569", cursor: "pointer", fontSize: "13px",
              }}>✕</button>
            )}
          </div>

          {/* Progress */}
          {loading && (
            <div>
              <p style={{ color: "#334155", fontSize: "10px", marginBottom: "6px" }}>{stageLabel}</p>
              <div style={{ background: "rgba(255,255,255,0.05)", borderRadius: "999px", height: "3px", overflow: "hidden" }}>
                {stage === "uploading"
                  ? <div style={{ height: "100%", width: `${uploadPct}%`, background: "#3b82f6", borderRadius: "999px", transition: "width 0.2s" }} />
                  : <div style={{ height: "100%", width: "35%", background: "linear-gradient(90deg,#1d4ed8,#3b82f6)", borderRadius: "999px", animation: "scan 1.3s ease-in-out infinite" }} />
                }
              </div>
            </div>
          )}

          {/* ── RESULT BLOCK ── */}
          {result && !result.error && (
            <div style={{
              borderRadius: "14px", padding: "16px",
              background: "rgba(255,255,255,0.02)",
              border: "1px solid rgba(255,255,255,0.07)",
              display: "flex", flexDirection: "column", gap: "14px",
            }}>
              {/* Gauge row */}
              <div style={{ display: "flex", alignItems: "center", gap: "14px" }}>
                <ConfidenceGauge confidence={result.confidence} prediction={result.prediction} />
                <div>
                  <p style={{ color: "#1e293b", fontSize: "9px", letterSpacing: "0.12em", textTransform: "uppercase", margin: "0 0 5px" }}>
                    Verdict
                  </p>
                  <AnimatedLabel prediction={result.prediction} />
                  <p style={{ color: "#1e293b", fontSize: "10px", margin: "6px 0 0", fontFamily: result.noFace ? "inherit" : "monospace" }}>
                    {result.noFace ? "No face detected in the submitted video." : `p = ${result.probability}`}
                  </p>
                </div>
              </div>

              {/* Divider */}
              <div style={{ height: "1px", background: "rgba(255,255,255,0.05)" }} />

              {/* Top-3 frames */}
              <Top3Frames frames={top3} />
            </div>
          )}

          {result?.error && (
            <div style={{
              padding: "12px 14px", borderRadius: "10px",
              background: "rgba(239,68,68,0.07)", border: "1px solid rgba(239,68,68,0.18)",
              color: "#f87171", fontSize: "12px",
            }}>⚠️ {result.error}</div>
          )}

          <style>{`
            @keyframes scan {
              0%   { margin-left: -40%; }
              100% { margin-left: 140%; }
            }
          `}</style>
        </div>

        {/* ══════════ RIGHT PANEL — Grad-CAM video ══════════ */}
        <div style={{
          flex: 1, display: "flex", flexDirection: "column",
          padding: "26px", background: "rgba(3,6,16,0.75)", overflow: "hidden",
        }}>
          {/* Header */}
          <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", marginBottom: "14px" }}>
            <div>
              <p style={{ color: "#1e293b", fontSize: "10px", letterSpacing: "0.12em", textTransform: "uppercase", margin: "0 0 3px" }}>
                Explainability
              </p>
              <h3 style={{ color: "#cbd5e1", fontSize: "16px", fontWeight: "600", margin: 0 }}>
                Grad-CAM · Face Region
              </h3>
            </div>
            {heatmapVideo && (
              <span style={{
                fontSize: "11px", color: "#22c55e",
                background: "rgba(34,197,94,0.08)", border: "1px solid rgba(34,197,94,0.18)",
                borderRadius: "999px", padding: "3px 10px",
              }}>● Face-crop · 4 fps · looping</span>
            )}
          </div>

          {/* Video container */}
          <div style={{
            flex: 1, borderRadius: "14px", overflow: "hidden",
            background: "rgba(0,0,0,0.55)", border: "1px solid rgba(255,255,255,0.04)",
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            {heatmapVideo ? (
              <video
                src={heatmapVideo} autoPlay loop controls
                style={{ width: "100%", height: "100%", objectFit: "contain" }}
              />
            ) : (
              <div style={{ textAlign: "center", padding: "40px" }}>
                {loading ? (
                  <>
                    <div style={{ fontSize: "40px", marginBottom: "12px" }}>
                      {stage === "uploading" ? "⬆️" : "🔬"}
                    </div>
                    <p style={{ color: "#334155", fontSize: "14px", margin: "0 0 6px" }}>
                      {stage === "uploading" ? "Uploading video…" : "Running inference · building heatmap video…"}
                    </p>
                    {stage === "analyzing" && (
                      <p style={{ color: "#1e293b", fontSize: "11px", margin: 0 }}>
                        Sliding-window GradCAM over face crops · 30 frames
                      </p>
                    )}
                  </>
                ) : (
                  <>
                    <div style={{ fontSize: "40px", marginBottom: "12px", opacity: 0.2 }}>🎞️</div>
                    <p style={{ color: "#1e293b", fontSize: "13px", margin: 0 }}>Heatmap video will appear here</p>
                  </>
                )}
              </div>
            )}
          </div>

          {/* Legend */}
          {heatmapVideo && (
            <div style={{ marginTop: "10px", display: "flex", justifyContent: "center", gap: "18px" }}>
              {[["#313695","Low"],["#74add1","Medium-low"],["#fee090","Medium-high"],["#d73027","High"]].map(([c,l]) => (
                <div key={l} style={{ display: "flex", alignItems: "center", gap: "5px" }}>
                  <div style={{ width: "9px", height: "9px", borderRadius: "2px", background: c, flexShrink: 0 }} />
                  <span style={{ color: "#1e293b", fontSize: "10px" }}>{l}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </BackgroundWrapper>
  );
}

/* ─────────────────────────────────────────────
   WEBCAM PAGE
───────────────────────────────────────────── */
function Webcam() {
  const videoRef    = useRef(null);
  const canvasRef   = useRef(null);
  const intervalRef = useRef(null);
  const streamRef   = useRef(null);
  const sendingRef  = useRef(false);
  const runningRef  = useRef(false);

  const [isRunning,    setIsRunning]    = useState(false);
  const [result,       setResult]       = useState("—");
  const [heatmap,      setHeatmap]      = useState(null);
  const [bufferStatus, setBufferStatus] = useState(0);

  const captureFrame = useCallback(async () => {
    if (!runningRef.current) return;
    if (sendingRef.current) return;
    const video = videoRef.current, canvas = canvasRef.current;
    if (!video || video.readyState !== video.HAVE_ENOUGH_DATA) return;
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
      if (!runningRef.current) return;
      if (!blob) return;
      sendingRef.current = true;
      const fd = new FormData();
      fd.append("frame", blob, "frame.jpg");
      try {
        const res  = await fetch("http://127.0.0.1:5000/predict_frame", { method: "POST", body: fd });
        const data = await res.json();
        if (data.no_face || data.status === "NoFaceDetected") {
          setBufferStatus(15);
          setResult(formatLivePrediction(data));
          setHeatmap(null);
          return;
        }
        if (data.status === "Buffering") {
          setBufferStatus(data.frames_collected);
          setResult(`Filling window… ${data.frames_collected}/15`);
          return;
        }
        setBufferStatus(15);
        setResult(formatLivePrediction(data));
        setHeatmap(data.heatmap ? `data:image/jpeg;base64,${data.heatmap}` : null);
      } catch (e) { console.error(e); }
      finally { sendingRef.current = false; }
    }, "image/jpeg", 0.7);
  }, []);

  const startCamera = async () => {
    try {
      const ms = await navigator.mediaDevices.getUserMedia({ video: true });
      videoRef.current.srcObject = ms;
      streamRef.current = ms;
      runningRef.current = true;
      setIsRunning(true); setBufferStatus(0);
      intervalRef.current = setInterval(captureFrame, 800);
    } catch { alert("Unable to access webcam"); }
  };

  const stopCamera = () => {
    runningRef.current = false;
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    clearInterval(intervalRef.current); intervalRef.current = null;
    sendingRef.current = false;
    setIsRunning(false); setResult("—"); setHeatmap(null); setBufferStatus(0);
    fetch("http://127.0.0.1:5000/reset_buffer", { method: "POST" }).catch(() => {});
  };

  useEffect(() => () => {
    runningRef.current = false;
    streamRef.current?.getTracks().forEach(t => t.stop());
    clearInterval(intervalRef.current);
  }, []);

  const resultColor = result.includes("NO FACE")   ? "text-yellow-400 bg-yellow-900/30"
    : result.includes("FAKE")                       ? "text-red-400 bg-red-900/30"
    : result.includes("REAL")                       ? "text-green-400 bg-green-900/30"
    : result.includes("UNCERTAIN")                  ? "text-yellow-400 bg-yellow-900/30"
    : "text-white";

  return (
    <BackgroundWrapper>
      <Header />
      <div className="h-[calc(100vh-70px)] px-6 py-4 flex gap-6">
        <div className="flex-1 bg-white/10 backdrop-blur-lg border border-white/20 rounded-2xl shadow-lg p-4 flex flex-col">
          <h2 className="text-white text-lg font-semibold mb-3">Live Webcam</h2>
          <video ref={videoRef} autoPlay playsInline className="w-full flex-1 bg-black rounded-lg object-cover" />
          <canvas ref={canvasRef} style={{ display: "none" }} />
          {isRunning && bufferStatus < 15 && (
            <div className="mt-2">
              <div className="w-full bg-gray-700 rounded-full h-1.5">
                <div className="bg-yellow-400 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${(bufferStatus / 15) * 100}%` }} />
              </div>
              <p className="text-yellow-300 text-xs mt-1 text-center">Filling window {bufferStatus}/15</p>
            </div>
          )}
          <div className="flex justify-between items-center mt-3">
            <div className="flex gap-3">
              <button onClick={startCamera} disabled={isRunning}  className="bg-green-600 text-white px-4 py-2 rounded-lg text-sm disabled:opacity-40">Start</button>
              <button onClick={stopCamera}  disabled={!isRunning} className="bg-red-600   text-white px-4 py-2 rounded-lg text-sm disabled:opacity-40">Stop</button>
            </div>
            <div className={`text-sm font-bold px-3 py-1 rounded-lg ${resultColor}`}>{result}</div>
          </div>
        </div>

        <div className="flex-1 bg-white/10 backdrop-blur-lg border border-white/20 rounded-2xl shadow-lg p-4 flex flex-col">
          <div className="flex justify-between items-center mb-3">
            <h2 className="text-white text-lg font-semibold">Grad-CAM Visualization</h2>
            {isRunning && heatmap && (
              <span className="text-xs text-green-400 bg-green-900/30 px-2 py-1 rounded-full animate-pulse">● Live</span>
            )}
          </div>
          <div className="flex-1 bg-black/30 rounded-lg flex items-center justify-center overflow-hidden">
            {heatmap
              ? <img src={heatmap} alt="GradCAM" className="max-h-full w-full object-contain rounded" />
              : <div className="text-center px-4">
                  <span className="text-gray-400 text-sm block">Heatmap will appear here</span>
                  {isRunning && <span className="text-gray-600 text-xs mt-2 block">Updated every ~2 seconds</span>}
                </div>
            }
          </div>
        </div>
      </div>
    </BackgroundWrapper>
  );
}

/* ─────────────────────────────────────────────
   SCREEN PAGE
───────────────────────────────────────────── */
// Legacy placeholder kept out of routes while the live monitor is active.
// eslint-disable-next-line no-unused-vars
function Screen() {
  return (
    <BackgroundWrapper>
      <Header />
      <div className="min-h-screen p-8 flex flex-col items-center">
        <h2 className="text-2xl font-bold mb-6 text-white">Video Call Monitoring</h2>
        <div className="bg-white p-6 rounded-xl shadow w-full max-w-2xl flex flex-col items-center">
          <div className="w-full h-64 bg-black text-white flex items-center justify-center rounded mb-4">
            Screen capture will appear here
          </div>
          <div className="flex gap-4">
            <button className="bg-green-600 text-white px-4 py-2 rounded hover:bg-green-700">Start Monitoring</button>
            <button className="bg-red-600   text-white px-4 py-2 rounded hover:bg-red-700">Stop</button>
          </div>
          <div className="mt-6 text-lg font-semibold text-gray-700">Detection Result: —</div>
          <div className="mt-6 w-full">
            <h3 className="font-bold mb-2">Grad-CAM Visualization</h3>
            <div className="w-full h-40 bg-gray-200 rounded flex items-center justify-center">Heatmap will appear here</div>
          </div>
        </div>
      </div>
    </BackgroundWrapper>
  );
}

/* ─────────────────────────────────────────────
   APP
───────────────────────────────────────────── */
function ScreenMonitor() {
  const videoRef    = useRef(null);
  const canvasRef   = useRef(null);
  const intervalRef = useRef(null);
  const streamRef   = useRef(null);
  const sendingRef  = useRef(false);
  const runningRef  = useRef(false);

  const [isRunning,    setIsRunning]    = useState(false);
  const [result,       setResult]       = useState("-");
  const [heatmap,      setHeatmap]      = useState(null);
  const [bufferStatus, setBufferStatus] = useState(0);
  const [error,        setError]        = useState("");

  const captureFrame = useCallback(async () => {
    if (!runningRef.current) return;
    if (sendingRef.current) return;
    const video = videoRef.current, canvas = canvasRef.current;
    if (!video || video.readyState !== video.HAVE_ENOUGH_DATA) return;
    if (!video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
      if (!runningRef.current) return;
      if (!blob) return;
      sendingRef.current = true;
      const fd = new FormData();
      fd.append("frame", blob, "screen-frame.jpg");
      try {
        const res = await fetch("http://127.0.0.1:5000/predict_frame", { method: "POST", body: fd });
        const data = await res.json();
        if (!runningRef.current) return;

        if (data.no_face || data.status === "NoFaceDetected") {
          setBufferStatus(15);
          setResult(formatLivePrediction(data));
          setHeatmap(null);
          return;
        }

        if (!res.ok || data.error) {
          setError(data.error || "Frame analysis failed.");
          return;
        }

        if (data.status === "Buffering") {
          setBufferStatus(data.frames_collected);
          setResult(`Filling window... ${data.frames_collected}/15`);
          return;
        }

        setBufferStatus(15);
        setResult(formatLivePrediction(data));
        setHeatmap(data.heatmap ? `data:image/jpeg;base64,${data.heatmap}` : null);
      } catch (e) {
        if (!runningRef.current) return;
        console.error(e);
        setError("Cannot reach backend on http://127.0.0.1:5000.");
      } finally {
        sendingRef.current = false;
      }
    }, "image/jpeg", 0.75);
  }, []);

  const stopMonitoring = useCallback(() => {
    runningRef.current = false;
    clearInterval(intervalRef.current);
    intervalRef.current = null;
    streamRef.current?.getTracks().forEach(t => {
      t.onended = null;
      t.stop();
    });
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.removeAttribute("src");
      videoRef.current.load();
    }
    sendingRef.current = false;
    setIsRunning(false);
    setResult("-");
    setHeatmap(null);
    setBufferStatus(0);
    setError("");
    fetch("http://127.0.0.1:5000/reset_buffer", { method: "POST" }).catch(() => {});
  }, []);

  const startMonitoring = async () => {
    if (!navigator.mediaDevices?.getDisplayMedia) {
      setError("Screen capture is not supported in this browser.");
      return;
    }

    try {
      setError("");
      await fetch("http://127.0.0.1:5000/reset_buffer", { method: "POST" }).catch(() => {});
      const ms = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 12, max: 15 } },
        audio: false,
      });
      streamRef.current = ms;
      videoRef.current.srcObject = ms;
      ms.getVideoTracks()[0]?.addEventListener("ended", stopMonitoring, { once: true });
      runningRef.current = true;
      setIsRunning(true);
      setBufferStatus(0);
      setResult("Filling window... 0/15");
      intervalRef.current = setInterval(captureFrame, 800);
    } catch (e) {
      if (e?.name !== "NotAllowedError") {
        console.error(e);
        setError("Unable to start screen capture.");
      }
      stopMonitoring();
    }
  };

  useEffect(() => () => {
    runningRef.current = false;
    streamRef.current?.getTracks().forEach(t => t.stop());
    clearInterval(intervalRef.current);
  }, []);

  const resultColor = result.includes("NO FACE")   ? "text-yellow-400 bg-yellow-900/30"
    : result.includes("FAKE")                       ? "text-red-400 bg-red-900/30"
    : result.includes("REAL")                       ? "text-green-400 bg-green-900/30"
    : result.includes("UNCERTAIN")                  ? "text-yellow-400 bg-yellow-900/30"
    : "text-white bg-white/10";

  return (
    <BackgroundWrapper>
      <Header />
      <div className="h-[calc(100vh-70px)] px-6 py-4 flex gap-6">
        <div className="flex-1 bg-white/10 backdrop-blur-lg border border-white/20 rounded-2xl shadow-lg p-4 flex flex-col">
          <div className="flex justify-between items-center mb-3">
            <h2 className="text-white text-lg font-semibold">Video Call Monitoring</h2>
            {isRunning && (
              <span className="text-xs text-green-400 bg-green-900/30 px-2 py-1 rounded-full animate-pulse">Live capture</span>
            )}
          </div>

          <div className="relative flex-1 bg-black rounded-lg overflow-hidden flex items-center justify-center">
            <video ref={videoRef} autoPlay muted playsInline className="w-full h-full object-contain" />
            {!isRunning && (
              <span className="absolute text-gray-400 text-sm px-4 text-center">
                Select the video call window, browser tab, or full screen to monitor.
              </span>
            )}
          </div>
          <canvas ref={canvasRef} style={{ display: "none" }} />

          {isRunning && bufferStatus < 15 && (
            <div className="mt-2">
              <div className="w-full bg-gray-700 rounded-full h-1.5">
                <div className="bg-yellow-400 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${(bufferStatus / 15) * 100}%` }} />
              </div>
              <p className="text-yellow-300 text-xs mt-1 text-center">Filling window {bufferStatus}/15</p>
            </div>
          )}

          {error && <div className="mt-2 text-xs text-red-300 bg-red-900/30 px-3 py-2 rounded-lg">{error}</div>}

          <div className="flex justify-between items-center mt-3 gap-3">
            <div className="flex gap-3">
              <button onClick={startMonitoring} disabled={isRunning} className="bg-green-600 text-white px-4 py-2 rounded-lg text-sm disabled:opacity-40 hover:bg-green-700">
                Start Monitoring
              </button>
              <button onClick={stopMonitoring} disabled={!isRunning} className="bg-red-600 text-white px-4 py-2 rounded-lg text-sm disabled:opacity-40 hover:bg-red-700">
                Stop
              </button>
            </div>
            <div className={`text-sm font-bold px-3 py-1 rounded-lg ${resultColor}`}>{result}</div>
          </div>
        </div>

        <div className="flex-1 bg-white/10 backdrop-blur-lg border border-white/20 rounded-2xl shadow-lg p-4 flex flex-col">
          <div className="flex justify-between items-center mb-3">
            <h2 className="text-white text-lg font-semibold">Grad-CAM Visualization</h2>
            {isRunning && heatmap && (
              <span className="text-xs text-green-400 bg-green-900/30 px-2 py-1 rounded-full animate-pulse">Live</span>
            )}
          </div>
          <div className="flex-1 bg-black/30 rounded-lg flex items-center justify-center overflow-hidden">
            {heatmap
              ? <img src={heatmap} alt="GradCAM" className="max-h-full w-full object-contain rounded" />
              : <div className="text-center px-4">
                  <span className="text-gray-400 text-sm block">Heatmap will appear here</span>
                  {isRunning && <span className="text-gray-600 text-xs mt-2 block">Updated every ~2 seconds</span>}
                </div>
            }
          </div>
        </div>
      </div>
    </BackgroundWrapper>
  );
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/"       element={<Dashboard />} />
        <Route path="/upload" element={<Upload />} />
        <Route path="/webcam" element={<Webcam />} />
        <Route path="/screen" element={<ScreenMonitor />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
