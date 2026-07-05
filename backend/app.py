"""
app.py — Flask backend for Deepfake Detection V3
Architecture: EfficientNet-B2 + FFT → Transformer → Attention Pooling

Key improvements over legacy EfficientNet-B0+GRU backend:
  - DeepfakeDetectorV3 with OPT_THRESHOLD=0.231, UNCERTAINTY_MARGIN=0.05
  - Async Grad-CAM worker: prediction @~4 FPS, Grad-CAM @~1 FPS
  - Temporal EMA smoothing: cam = 0.90*prev + 0.10*new
  - Sliding 16-frame window for webcam / video-call modes
  - 32-frame mode for uploaded videos (accuracy priority)
  - REAL / FAKE / UNCERTAIN output with calibrated confidence
"""

import os

print("\n===================================")
print("RUNNING FILE:")
print(os.path.abspath(__file__))
print("===================================\n")
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import base64
import tempfile
import threading
import time
import math
from collections import deque

import cv2
cv2.ocl.setUseOpenCL(False)
cv2.setUseOptimized(False)

import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── V3 imports ──────────────────────────────────────────────────── #
from models.deepfake_v3 import (
    DeepfakeDetectorV3,
    OPT_THRESHOLD,
    REAL_THRESHOLD,
    FAKE_THRESHOLD,
)
from models.inference import (
    load_v3_model,
    SequenceGradCAM,
    predict,
    get_per_frame_scores,
    bgr_frame_to_tensor,
    preprocess,
    DEPLOY_SEQ_LEN,
    UPLOAD_SEQ_LEN,
    make_decision,
)

app = Flask(__name__)
CORS(app)

# ------------------------------------------------------------------ #
#  DIRECTORIES
# ------------------------------------------------------------------ #
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------------------------------------------------------ #
#  CONFIG
# ------------------------------------------------------------------ #
LIVE_SEQ_LEN         = DEPLOY_SEQ_LEN   # 16-frame sliding window
GRADCAM_ALPHA        = 0.90             # EMA smoothing (higher = smoother)
GRADCAM_INTERVAL     = 1.0             # seconds between Grad-CAM updates
FRAMES_FOR_UPLOAD    = UPLOAD_SEQ_LEN  # 32 for accuracy
NO_FACE_LABEL        = "NO FACE DETECTED"
NO_FACE_GRACE_FRAMES = 8
JPEG_QUALITY         = 82

# ------------------------------------------------------------------ #
#  DEVICE & MODELS
# ------------------------------------------------------------------ #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[app] Using device: {device}")

# Main inference model (GPU if available)
model_main = load_v3_model(device=device)

# Dedicated CPU model for async Grad-CAM (avoids contention with main model)
model_gradcam = load_v3_model(device=device)

# Grad-CAM instance for live webcam/screen worker
gradcam_live = SequenceGradCAM(model_gradcam)

print("[app] All models loaded.")

# ------------------------------------------------------------------ #
#  SHARED STATE  (webcam / screen monitor)
# ------------------------------------------------------------------ #
frame_buffer      = deque(maxlen=LIVE_SEQ_LEN)
frame_buffer_lock = threading.Lock()

# Heatmap state (written by Grad-CAM thread, read by predict route)
last_heatmap_b64  = None
last_raw_frame    = None
last_face_bbox    = None
no_face_streak    = 0
heatmap_lock      = threading.Lock()

# ------------------------------------------------------------------ #
#  FACE DETECTION
# ------------------------------------------------------------------ #
face_cascade     = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
face_alt_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
profile_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
eye_cascade      = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


def clamp_bbox(bbox, shape):
    x, y, w, h = [int(v) for v in bbox]
    H, W = shape[:2]
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return (x, y, w, h)


def expand_bbox(bbox, shape, scale=1.35):
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    side   = max(w, h) * scale
    return clamp_bbox((cx - side / 2, cy - side / 2, side, side), shape)


def crop_from_bbox(frame_bgr, bbox):
    x, y, w, h = clamp_bbox(bbox, frame_bgr.shape)
    return frame_bgr[y:y + h, x:x + w], (x, y, w, h)


def _cascade(casc, gray, sf, mn, ms):
    if casc.empty():
        return []
    res = casc.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn,
                                 minSize=ms, flags=cv2.CASCADE_SCALE_IMAGE)
    return list(res)


def _eye_fallback(gray, shape):
    if eye_cascade.empty():
        return None
    eyes = eye_cascade.detectMultiScale(gray, 1.08, 4, minSize=(18, 18),
                                         flags=cv2.CASCADE_SCALE_IMAGE)
    if len(eyes) == 0:
        return None
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)
    ex, ey, ew, eh = eyes[0]
    side = max(ew * 4.2, eh * 4.2, 90)
    x = ex + ew / 2 - side / 2
    y = ey + eh / 2 - side * 0.38
    return clamp_bbox((x, y, side, side), shape)


def detect_face(frame_bgr, fallback_bbox=None):
    gray     = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray     = cv2.equalizeHist(gray)
    H, W     = gray.shape[:2]
    min_side = max(32, int(min(W, H) * 0.055))

    candidates = []
    for casc in (face_cascade, face_alt_cascade):
        candidates.extend(_cascade(casc, gray, 1.1,  4, (min_side, min_side)))
        candidates.extend(_cascade(casc, gray, 1.05, 3, (min_side, min_side)))
    candidates.extend(_cascade(profile_cascade, gray, 1.08, 3, (min_side, min_side)))

    flipped = cv2.flip(gray, 1)
    candidates.extend(
        (W - x - w, y, w, h)
        for x, y, w, h in _cascade(profile_cascade, flipped, 1.08, 3, (min_side, min_side))
    )

    eye_c = _eye_fallback(gray, frame_bgr.shape)
    if eye_c:
        candidates.append(eye_c)

    if candidates:
        fx, fy, fw, fh = max(candidates, key=lambda b: b[2] * b[3])
        bbox = expand_bbox(clamp_bbox((fx, fy, fw, fh), frame_bgr.shape),
                           frame_bgr.shape, scale=1.18)
        return crop_from_bbox(frame_bgr, bbox)

    if fallback_bbox is not None:
        return crop_from_bbox(frame_bgr,
                              expand_bbox(fallback_bbox, frame_bgr.shape, scale=1.2))

    return frame_bgr, None


def no_face_response(status="NoFaceDetected", filename=None):
    payload = {
        "status"     : status,
        "no_face"    : True,
        "message"    : "No face detected",
        "prediction" : NO_FACE_LABEL,
        "probability": None,
        "confidence" : 0,
        "heatmap"    : None,
    }
    if filename:
        payload["filename"] = filename
    return payload


# ------------------------------------------------------------------ #
#  GRAD-CAM OVERLAY BUILDER
# ------------------------------------------------------------------ #
def build_gradcam_overlay(raw_frame: np.ndarray,
                           face_bbox,
                           cam: np.ndarray,
                           quality: int = JPEG_QUALITY) -> str:
    """
    Overlays the Grad-CAM heatmap onto the face region of the raw frame.
    Returns base64-encoded JPEG string.
    """
    full = raw_frame.copy()
    if face_bbox is not None:
        fx, fy, fw, fh = face_bbox
        hm_color = cv2.applyColorMap(
            np.uint8(255 * cv2.resize(cam, (fw, fh))), cv2.COLORMAP_JET
        )
        face_region      = full[fy:fy + fh, fx:fx + fw].copy()
        blended          = cv2.addWeighted(face_region, 0.55, hm_color, 0.45, 0)
        full[fy:fy + fh, fx:fx + fw] = blended
        cv2.rectangle(full, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
    else:
        # No bbox: overlay on full frame
        hm_color = cv2.applyColorMap(
            np.uint8(255 * cv2.resize(cam, (full.shape[1], full.shape[0]))), cv2.COLORMAP_JET
        )
        full = cv2.addWeighted(full, 0.55, hm_color, 0.45, 0)

    _, enc = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(enc).decode("utf-8")


# ------------------------------------------------------------------ #
#  ASYNC GRAD-CAM WORKER  (for webcam / screen monitor)
# ------------------------------------------------------------------ #
def gradcam_worker():
    """
    Background thread:
      - Wakes every GRADCAM_INTERVAL seconds
      - Copies current frame buffer
      - Runs forward+backward on Grad-CAM model (CPU)
      - Applies EMA smoothing (alpha=0.90)
      - Writes overlay to last_heatmap_b64
    """
    global last_heatmap_b64
    print("[gradcam_worker] Started.")

    while True:
        time.sleep(GRADCAM_INTERVAL)

        with frame_buffer_lock:
            if len(frame_buffer) < LIVE_SEQ_LEN:
                continue
            buf = list(frame_buffer)

        with heatmap_lock:
            raw  = last_raw_frame
            bbox = last_face_bbox

        if raw is None:
            continue

        try:
            # Stack frames → (1, T, C, H, W)
            vt = torch.stack(buf).unsqueeze(0)   # (1, 16, C, H, W)
            
            # Push tensor to GPU and enable gradients for Grad-CAM
            vt = vt.to(device)
            vt = vt.detach().requires_grad_(True)

            # CRITICAL: Must be eval(), NOT train() to prevent BatchNorm bugs
            model_gradcam.eval() 
            model_gradcam.zero_grad()

            logit = model_gradcam(vt)
            prob  = torch.sigmoid(logit).item()
            logit.backward()

            # Generate CAM with EMA smoothing
            cam = gradcam_live.generate(smooth_alpha=GRADCAM_ALPHA)
            if cam is None:
                continue

            heatmap_b64 = build_gradcam_overlay(raw, bbox, cam)

            with heatmap_lock:
                last_heatmap_b64 = heatmap_b64

            label, conf = make_decision(prob)
            print(f"[gradcam_worker] prob={prob:.3f}  label={label}  conf={conf:.2f}")

        except Exception as exc:
            print(f"[gradcam_worker] Error: {exc}")


threading.Thread(target=gradcam_worker, daemon=True).start()


# ------------------------------------------------------------------ #
#  VIDEO EXTRACTION HELPERS
# ------------------------------------------------------------------ #
def compute_uniform_indices(total: int, n: int):
    return np.linspace(0, total - 1, n, dtype=int)


def extract_frames_for_upload(path: str, n_frames: int = FRAMES_FOR_UPLOAD):
    """
    Uniformly sample n_frames from the video.
    Returns (tensor (1, T, C, H, W), raw_frames list, face_count).
    """
    cap   = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None, None, 0

    idx_set = set(compute_uniform_indices(total, n_frames))
    tensors, raws, cur, face_count = [], [], 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if cur in idx_set:
            raws.append(frame.copy())
            face_crop, bbox = detect_face(frame)
            if bbox is not None:
                face_count += 1
            tensors.append(bgr_frame_to_tensor(face_crop))
            if len(tensors) == n_frames:
                break
        cur += 1

    cap.release()

    if len(tensors) != n_frames:
        return None, None, 0

    vt = torch.stack(tensors).unsqueeze(0)   # (1, T, C, H, W)
    return vt, raws, face_count


def frame_to_b64_jpg(frame_bgr, quality=85):
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


# ------------------------------------------------------------------ #
#  TOP-3 SUSPICIOUS FRAMES
# ------------------------------------------------------------------ #
def build_top3_thumbnails(raw_frames, per_frame_scores):
    ranked = sorted(enumerate(per_frame_scores), key=lambda x: x[1], reverse=True)[:3]
    top3   = []
    for rank, (fi, score) in enumerate(ranked):
        frame     = raw_frames[fi].copy()
        face_crop, _ = detect_face(frame)
        thumb     = cv2.resize(face_crop, (180, 180))

        label_str = f"#{rank+1}  {score*100:.1f}%"
        color     = (0, 0, 220) if score >= OPT_THRESHOLD else (0, 180, 0)
        cv2.rectangle(thumb, (0, 0), (180, 28), (0, 0, 0), -1)
        cv2.putText(thumb, label_str, (6, 19),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1, cv2.LINE_AA)

        top3.append({
            "frame_index": fi,
            "score"      : round(score * 100, 1),
            "thumbnail"  : frame_to_b64_jpg(thumb, quality=82),
        })
    return top3


# ------------------------------------------------------------------ #
#  HEATMAP VIDEO  (upload mode — per-frame Grad-CAM)
# ------------------------------------------------------------------ #
def build_heatmap_video(raw_frames, vt_cpu, per_frame_scores, label, confidence_pct):
    """
    Builds a per-frame Grad-CAM video for the upload results panel.
    Uses a fresh model instance to avoid interfering with live inference.
    """
    try:
        cam_model = load_v3_model(device=torch.device("cpu"))
        cam_model.eval()
        per_frame_gc = SequenceGradCAM(cam_model)

        OUTPUT_SIZE  = 480
        tmp_path     = os.path.join(tempfile.gettempdir(), "gradcam_v3.mp4")

        # Windows-safe codec
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            tmp_path,
            fourcc,
            4,
            (OUTPUT_SIZE, OUTPUT_SIZE)
        )

        print("[GradCAM] VideoWriter opened:", writer.isOpened())

        if not writer.isOpened():
            raise RuntimeError(
                f"Failed to create VideoWriter: {tmp_path}"
            )

        label_color = (
            (60,  60,  220) if label == "FAKE"
            else (40, 200,  40) if label == "REAL"
            else (30, 165, 245)
        )

        total = vt_cpu.size(1)
        print(f"[GradCAM] Processing {total} frames…")
        
        for i in range(total):
            try:
                start = max(0, i + 1 - LIVE_SEQ_LEN)
                end   = i + 1
                clip  = vt_cpu[:, start:end]

                # Enable grad for Grad-CAM backward pass
                with torch.enable_grad():
                    clip_grad = clip.detach().requires_grad_(True)
                    cam_model.zero_grad()
                    logit = cam_model(clip_grad)
                    logit.backward()
                    cam = per_frame_gc.generate(smooth_alpha=0.75)

                # Face crop canvas
                raw        = raw_frames[i].copy()
                face_crop, _ = detect_face(raw)
                if face_crop is None:
                    canvas = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE, 3), dtype=np.uint8)
                else:
                    canvas = cv2.resize(face_crop, (OUTPUT_SIZE, OUTPUT_SIZE))

                if cam is not None:
                    hm_r   = cv2.resize(cam, (OUTPUT_SIZE, OUTPUT_SIZE))
                    hm_col = cv2.applyColorMap(np.uint8(255 * hm_r), cv2.COLORMAP_JET)
                    canvas = cv2.addWeighted(canvas, 0.58, hm_col, 0.42, 0)

                # Score bar
                frame_score = per_frame_scores[i]
                bar_w       = int(OUTPUT_SIZE * frame_score)
                bar_col     = (60, 60, 220) if frame_score >= OPT_THRESHOLD else (40, 200, 40)
                cv2.rectangle(canvas, (0, OUTPUT_SIZE - 6), (OUTPUT_SIZE, OUTPUT_SIZE), (30, 30, 30), -1)
                cv2.rectangle(canvas, (0, OUTPUT_SIZE - 6), (bar_w, OUTPUT_SIZE), bar_col, -1)

                # Top banner
                cv2.rectangle(canvas, (0, 0), (OUTPUT_SIZE, 38), (0, 0, 0), -1)
                cv2.putText(canvas, f"{label}  {confidence_pct:.1f}%", (10, 26),
                            cv2.FONT_HERSHEY_DUPLEX, 0.75, label_color, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Frame {i+1:02d}/{total}  score {frame_score*100:.0f}%",
                            (OUTPUT_SIZE - 220, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

                writer.write(canvas)
                
            except Exception as e:
                print(f"[GradCAM] Error processing frame {i}: {e}")
                continue

        writer.release()
        per_frame_gc.remove_hooks()

        print(f"[GradCAM] Video saved to {tmp_path}")

        with open(tmp_path, "rb") as f:
            video_data = f.read()
            video_b64 = base64.b64encode(video_data).decode("utf-8")
        
        print(f"[GradCAM] Video base64 size: {len(video_b64)} bytes")
        os.remove(tmp_path)
        return video_b64
        
    except Exception as e:
        print(f"[GradCAM] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ------------------------------------------------------------------ #
#  ROUTES
# ------------------------------------------------------------------ #
@app.route("/")
def home():
    return "Backend running — DeepfakeDetectorV3 (EfficientNet-B2 + FFT + Transformer)"


@app.route("/reset_buffer", methods=["POST"])
def reset_buffer():
    global last_heatmap_b64, last_raw_frame, last_face_bbox, no_face_streak
    with frame_buffer_lock:
        frame_buffer.clear()
    with heatmap_lock:
        last_heatmap_b64 = None
        last_raw_frame   = None
        last_face_bbox   = None
        no_face_streak   = 0
    gradcam_live.reset()
    return jsonify({"status": "ok"})


# ------------------------------------------------------------------ #
#  UPLOAD ROUTE  (32-frame accuracy mode)
# ------------------------------------------------------------------ #
@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    video = request.files["video"]
    path  = os.path.join(UPLOAD_FOLDER, video.filename)
    video.save(path)

    vt, raw_frames, face_count = extract_frames_for_upload(path, n_frames=FRAMES_FOR_UPLOAD)
    if vt is None:
        return jsonify({"error": "Could not process video"}), 500
    if face_count == 0:
        return jsonify(no_face_response(filename=video.filename))

    # ── Full-sequence inference (GPU) ──────────────────────────── #
    result = predict(model_main, vt, device)
    label, prob, conf = result["label"], result["probability"], result["confidence"]

    # ── Per-frame sliding-window scores ───────────────────────── #
    print("[upload] Computing per-frame scores…")
    vt_gpu = vt.to(device)
    per_frame_scores = get_per_frame_scores(
        model_main,
        vt_gpu,
        window=LIVE_SEQ_LEN
    )

    # ── Top-3 suspicious frames ───────────────────────────────── #
    print("[upload] Extracting top-3 frames…")
    top3 = build_top3_thumbnails(raw_frames, per_frame_scores)

    # ── Grad-CAM heatmap video ────────────────────────────────── #
   # print("[upload] Building Grad-CAM video…")
    #vt_cpu = vt.cpu()
    #video_b64 = build_heatmap_video(
     #   raw_frames,
      #  vt_cpu,
       # per_frame_scores,
        #label,
        #conf * 100
    #)
   # print("[upload] Done.")
    print("[upload] Skipping Grad-CAM video...")
    video_b64 = None
    print("[upload] Done.")

    response = {
        "filename"        : video.filename,
        "prediction"      : label,
        "probability"     : prob,
        "confidence"      : round(conf * 100, 2),
        "per_frame_scores": per_frame_scores,
        "top3_frames"     : top3,
        "status"          : "Success",
    }
    
    # Only include video if generation succeeded
    if video_b64:
        response["heatmap_video"] = video_b64
    else:
        print("[upload] Warning: heatmap_video is None")
    
    return jsonify(response)


# ------------------------------------------------------------------ #
#  LIVE FRAME ROUTE  (webcam + screen monitor — 16-frame sliding)
# ------------------------------------------------------------------ #
@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    global last_raw_frame, last_face_bbox, last_heatmap_b64, no_face_streak

    if "frame" not in request.files:
        return jsonify({"error": "No frame provided"}), 400

    fb    = np.frombuffer(request.files["frame"].read(), np.uint8)
    frame = cv2.imdecode(fb, cv2.IMREAD_COLOR)

    # ── Face detection ─────────────────────────────────────────── #
    with heatmap_lock:
        fallback_bbox = last_face_bbox

    face_crop, bbox = detect_face(frame)
    detected_now    = bbox is not None

    if not detected_now:
        no_face_streak += 1
        if fallback_bbox is not None and no_face_streak <= NO_FACE_GRACE_FRAMES:
            face_crop, bbox = detect_face(frame, fallback_bbox=fallback_bbox)

    if bbox is None:
        with frame_buffer_lock:
            frame_buffer.clear()
        with heatmap_lock:
            last_raw_frame   = frame.copy()
            last_face_bbox   = None
            last_heatmap_b64 = None
        gradcam_live.reset()
        return jsonify(no_face_response())

    if detected_now:
        no_face_streak = 0

    tensor = bgr_frame_to_tensor(face_crop)

    with frame_buffer_lock:
        frame_buffer.append(tensor)
        buf_len = len(frame_buffer)

    with heatmap_lock:
        last_raw_frame = frame.copy()
        last_face_bbox = bbox

    if buf_len < LIVE_SEQ_LEN:
        return jsonify({"status": "Buffering", "frames_collected": buf_len})

    # ── Inference ──────────────────────────────────────────────── #
    with frame_buffer_lock:
        vt = torch.stack(list(frame_buffer)).unsqueeze(0)

    result = predict(model_main, vt, device)
    label  = result["label"]
    prob   = result["probability"]
    conf   = result["confidence"]

    with heatmap_lock:
        current_hm = last_heatmap_b64

    return jsonify({
        "prediction" : label,
        "probability": prob,
        "confidence" : round(conf * 100, 2),
        "heatmap"    : current_hm,
    })

print("\nREGISTERED ROUTES:")
print(app.url_map)
print()
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)