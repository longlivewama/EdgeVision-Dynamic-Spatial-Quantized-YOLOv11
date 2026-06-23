"""
app.py — Production-grade Streamlit Web UI for YOLOv11 Two-Class Object Detection.
====================================================================================
A beautiful, dark glassmorphism dashboard for real-time and static image inference
using a trained YOLOv11 nano model on Apple Silicon hardware.

Two-class support
-----------------
    Class 0 : square     → Neon Green  (#00ff88) bounding boxes
    Class 1 : rectangle  → Electric Blue (#00d2ff) bounding boxes

Custom bounding box rendering replaces Ultralytics' default annotations to
enforce class-specific colors with crisp line rendering and smooth semi-transparent
label backgrounds.

Run with:
    streamlit run app.py

Dependencies:
    pip install streamlit ultralytics opencv-python-headless Pillow torch
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page config — MUST be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="YOLOv11 Target Detector",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Two-class constants
# ---------------------------------------------------------------------------
MODEL_PATH  = Path("/Users/wama/Documents/grad_data/runs/detect/runs/detect/square_yolo11n_mps/weights/best.onnx")

# Class definitions  ——  index must match data.yaml
CLASS_NAMES: dict[int, str] = {
    0: "square",
    1: "rectangle",
}

# Per-class bounding box colors (BGR for OpenCV, hex for CSS)
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (0x88, 0xff, 0x00),   # Neon Green   #00ff88 → BGR (0x88, 0xff, 0x00)
    1: (0xff, 0xd2, 0x00),   # Electric Blue #00d2ff → BGR (0xff, 0xd2, 0x00)
}
CLASS_COLORS_HEX: dict[int, str] = {
    0: "#00ff88",   # Neon Green
    1: "#00d2ff",   # Electric Blue
}
CLASS_COLORS_DIM: dict[int, str] = {
    0: "#00cc6a",
    1: "#00a8cc",
}

# ---------------------------------------------------------------------------
# Custom CSS — dark glassmorphism dashboard
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global reset & font ─────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #e2e8f0;
}

/* ── App background ──────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #050508 0%, #0a0d1a 40%, #060b14 100%);
    background-attachment: fixed;
}

/* ── Main block padding ──────────────────────────────────────────────── */
.block-container {
    padding: 1.5rem 2rem 2rem 2rem !important;
    max-width: 1400px;
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(10, 14, 28, 0.95);
    border-right: 1px solid rgba(0, 255, 136, 0.12);
    backdrop-filter: blur(20px);
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem !important;
}

/* ── Glassmorphism card ──────────────────────────────────────────────── */
.glass-card {
    background: rgba(16, 22, 42, 0.70);
    border: 1px solid rgba(0, 255, 136, 0.10);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    backdrop-filter: blur(24px);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45),
                inset 0 1px 0 rgba(255,255,255,0.04);
    margin-bottom: 1rem;
}

/* ── Section title ───────────────────────────────────────────────────── */
.section-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #00ff88;
    margin-bottom: 0.6rem;
    opacity: 0.85;
}

/* ── Page hero title ─────────────────────────────────────────────────── */
.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ffffff 0%, #00ff88 55%, #00d2ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin: 0;
}
.hero-sub {
    font-size: 0.9rem;
    color: #64748b;
    margin-top: 0.3rem;
    font-weight: 400;
}

/* ── Status indicator ────────────────────────────────────────────────── */
.status-dot-online {
    display: inline-block;
    width: 9px; height: 9px;
    border-radius: 50%;
    background: #00ff88;
    box-shadow: 0 0 8px #00ff88, 0 0 16px rgba(0,255,136,0.4);
    animation: pulse 2s ease-in-out infinite;
    margin-right: 7px;
    vertical-align: middle;
}
.status-dot-warn {
    display: inline-block;
    width: 9px; height: 9px;
    border-radius: 50%;
    background: #fbbf24;
    box-shadow: 0 0 8px #fbbf24;
    margin-right: 7px;
    vertical-align: middle;
}
@keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 8px #00ff88, 0 0 16px rgba(0,255,136,0.4); }
    50%       { opacity: 0.6; box-shadow: 0 0 4px #00ff88; }
}
.status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.28rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.8rem;
}
.status-row:last-child { border-bottom: none; }
.status-key { color: #94a3b8; }
.status-val {
    font-family: 'JetBrains Mono', monospace;
    color: #00ff88;
    font-size: 0.75rem;
}
.status-val-warn {
    font-family: 'JetBrains Mono', monospace;
    color: #fbbf24;
    font-size: 0.75rem;
}

/* ── Metric card ─────────────────────────────────────────────────────── */
.metric-box {
    background: rgba(0, 255, 136, 0.05);
    border: 1px solid rgba(0, 255, 136, 0.15);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-box-blue {
    background: rgba(0, 210, 255, 0.05);
    border: 1px solid rgba(0, 210, 255, 0.15);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #00ff88;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1;
}
.metric-value-blue {
    font-size: 2rem;
    font-weight: 700;
    color: #00d2ff;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.35rem;
}

/* ── Image container ─────────────────────────────────────────────────── */
.img-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #00ff88;
    text-align: center;
    margin-bottom: 0.5rem;
}

/* ── Class legend chips ──────────────────────────────────────────────── */
.class-chip-sq {
    display: inline-block;
    background: rgba(0, 255, 136, 0.12);
    border: 1px solid rgba(0, 255, 136, 0.40);
    color: #00ff88;
    border-radius: 6px;
    padding: 0.15rem 0.6rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-right: 0.4rem;
}
.class-chip-rect {
    display: inline-block;
    background: rgba(0, 210, 255, 0.12);
    border: 1px solid rgba(0, 210, 255, 0.40);
    color: #00d2ff;
    border-radius: 6px;
    padding: 0.15rem 0.6rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(16, 22, 42, 0.6);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(0, 255, 136, 0.08);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    color: #64748b;
    font-weight: 500;
    font-size: 0.85rem;
    padding: 0.5rem 1.4rem;
    transition: all 0.2s ease;
    border: none;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,255,136,0.15), rgba(0,210,255,0.10)) !important;
    color: #00ff88 !important;
    border: 1px solid rgba(0,255,136,0.25) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding-top: 1.2rem;
}

/* ── File uploader ───────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: rgba(16, 22, 42, 0.50);
    border: 2px dashed rgba(0, 255, 136, 0.20);
    border-radius: 14px;
    padding: 1rem;
    transition: border-color 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(0, 255, 136, 0.45);
}

/* ── Sliders ─────────────────────────────────────────────────────────── */
[data-testid="stSlider"] [role="slider"] {
    background-color: #00ff88 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="progressbar"] {
    background: linear-gradient(90deg, #00ff88, #00d2ff) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,255,136,0.12), rgba(0,210,255,0.08));
    border: 1px solid rgba(0,255,136,0.30);
    color: #00ff88;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,255,136,0.22), rgba(0,210,255,0.15));
    border-color: rgba(0,255,136,0.55);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(0,255,136,0.2);
}

/* ── Alert / error boxes ─────────────────────────────────────────────── */
[data-testid="stAlert"] { border-radius: 12px; }

/* ── Sidebar markdown text ───────────────────────────────────────────── */
.sidebar-spec-table {
    font-size: 0.78rem;
    color: #94a3b8;
    line-height: 1.7;
}
.sidebar-spec-table strong { color: #e2e8f0; }

/* ── Divider ─────────────────────────────────────────────────────────── */
.neon-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,255,136,0.3), transparent);
    margin: 0.8rem 0;
    border: none;
}
.blue-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,210,255,0.3), transparent);
    margin: 0.8rem 0;
    border: none;
}

/* ── Webcam state badge ──────────────────────────────────────────────── */
.badge-live {
    display: inline-block;
    background: rgba(0,255,136,0.12);
    border: 1px solid rgba(0,255,136,0.35);
    color: #00ff88;
    border-radius: 20px;
    padding: 0.2rem 0.75rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin-left: 0.5rem;
    vertical-align: middle;
}
.badge-stopped {
    display: inline-block;
    background: rgba(100,116,139,0.12);
    border: 1px solid rgba(100,116,139,0.25);
    color: #64748b;
    border-radius: 20px;
    padding: 0.2rem 0.75rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin-left: 0.5rem;
    vertical-align: middle;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "webcam_active" not in st.session_state:
    st.session_state.webcam_active = False
if "cap" not in st.session_state:
    st.session_state.cap = None


# ---------------------------------------------------------------------------
# Model loading (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    """Load the YOLOv11 model once and cache it for the session."""
    from ultralytics import YOLO
    model = YOLO(path)
    # Verify the model's class names match expected two-class configuration
    nc    = len(model.names)
    names = list(model.names.values()) if hasattr(model.names, "values") else model.names
    return model, nc, names


# ---------------------------------------------------------------------------
# Custom bounding box renderer (class-color-coded)
# ---------------------------------------------------------------------------
def draw_custom_boxes(
    image: np.ndarray,
    detections: list,
    line_width: int = 2,
    font_scale: float = 0.55,
    font_thickness: int = 1,
) -> np.ndarray:
    """
    Draw class-color-coded bounding boxes and confidence labels on an RGB image.

    Color mapping:
        Class 0 (square)     → Neon Green  #00ff88
        Class 1 (rectangle)  → Electric Blue #00d2ff

    Args:
        image:      RGB uint8 numpy array.
        detections: List of dicts with keys 'xyxy', 'conf', 'cls'.
        line_width: Box line thickness in pixels.
        font_scale: OpenCV font scale for label text.

    Returns:
        RGB uint8 numpy array with annotations drawn.
    """
    result = image.copy()

    for det in detections:
        cls_id = int(det["cls"])
        conf   = float(det["conf"])
        x1, y1, x2, y2 = [int(v) for v in det["xyxy"]]

        # Look up class-specific color (default to white for unknown classes)
        bgr = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
        name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
        label = f"{name}  {conf:.2f}"

        # Draw bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), bgr, line_width)

        # Compute label background rectangle
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad    = 4
        lx1    = x1
        ly1    = max(0, y1 - text_h - baseline - 2 * pad)
        lx2    = min(result.shape[1], x1 + text_w + 2 * pad)
        ly2    = y1

        # Semi-transparent filled label background
        overlay = result.copy()
        cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), bgr, -1)
        alpha_label = 0.72
        cv2.addWeighted(overlay, alpha_label, result, 1 - alpha_label, 0, result)

        # Label text (black for readability on colored background)
        cv2.putText(
            result, label,
            (lx1 + pad, ly2 - baseline - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA,
        )

    return result


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def run_inference(
    model,
    image: np.ndarray,
    conf: float,
    iou: float,
) -> tuple[np.ndarray, list, float]:
    """
    Run YOLOv11 inference on an RGB numpy array.

    Returns:
        annotated_image (RGB ndarray with custom color-coded boxes),
        detections (list of dicts with bbox, conf, cls),
        inference_ms (float)
    """
    t0 = time.perf_counter()
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        verbose=False,
    )
    inference_ms = (time.perf_counter() - t0) * 1000

    result = results[0]

    # Parse detections
    detections: list = []
    if result.boxes is not None:
        for box in result.boxes:
            detections.append({
                "xyxy": box.xyxy[0].tolist(),
                "conf": float(box.conf[0]),
                "cls":  int(box.cls[0]),
            })

    # Custom color-coded annotation (replaces Ultralytics default)
    annotated_rgb = draw_custom_boxes(image, detections)

    return annotated_rgb, detections, inference_ms


# ---------------------------------------------------------------------------
# Utility: release webcam cleanly
# ---------------------------------------------------------------------------
def _release_camera() -> None:
    if st.session_state.cap is not None:
        try:
            st.session_state.cap.release()
        except Exception:
            pass
        st.session_state.cap = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:

    # ── Title ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding: 0.5rem 0 1rem 0;'>
        <div style='font-size:1.9rem; margin-bottom:0.3rem;'>🎯</div>
        <div style='font-size:1.05rem; font-weight:700; color:#e2e8f0;
                    letter-spacing:0.02em;'>Project Dashboard</div>
        <div style='font-size:0.72rem; color:#475569; margin-top:0.2rem;'>
            YOLOv11 · Two-Class Detector
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Class Legend ───────────────────────────────────────────────────────
    st.markdown('<div class="section-title">🎨 Class Color Legend</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card" style="padding:0.8rem 1rem;">
        <div style="margin-bottom:0.5rem;">
            <span class="class-chip-sq">■ square</span>
            <span style="font-size:0.75rem; color:#64748b;">ID: 0 · Neon Green</span>
        </div>
        <div>
            <span class="class-chip-rect">■ rectangle</span>
            <span style="font-size:0.75rem; color:#64748b;">ID: 1 · Electric Blue</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── System Status ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title">⚡ System Status</div>', unsafe_allow_html=True)

    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    try:
        import torch
        torch_version = torch.__version__
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            device_label  = "MPS (Apple Silicon)"
            device_online = True
        else:
            device_label  = "CPU (MPS unavailable)"
            device_online = False
    except ImportError:
        torch_version = "not installed"
        device_label  = "Unknown"
        device_online = False

    try:
        import ultralytics
        ult_version = ultralytics.__version__
    except ImportError:
        ult_version = "not installed"

    model_exists = MODEL_PATH.exists()

    dot_device = '<span class="status-dot-online"></span>' if device_online  else '<span class="status-dot-warn"></span>'
    dot_model  = '<span class="status-dot-online"></span>' if model_exists   else '<span class="status-dot-warn"></span>'
    val_device = f'<span class="status-val">{device_label}</span>'          if device_online  else f'<span class="status-val-warn">{device_label}</span>'
    val_model  = f'<span class="status-val">Loaded ✓</span>'               if model_exists   else f'<span class="status-val-warn">Not found ✗</span>'

    st.markdown(f"""
    <div class="glass-card" style="padding:0.9rem 1rem;">
        <div class="status-row">
            <span class="status-key">Python</span>
            <span class="status-val">{py_version}</span>
        </div>
        <div class="status-row">
            <span class="status-key">PyTorch</span>
            <span class="status-val">{torch_version}</span>
        </div>
        <div class="status-row">
            <span class="status-key">Ultralytics</span>
            <span class="status-val">{ult_version}</span>
        </div>
        <div class="status-row">
            <span class="status-key">Device</span>
            {dot_device}{val_device}
        </div>
        <div class="status-row">
            <span class="status-key">Model</span>
            {dot_model}{val_model}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Inference Controls ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">🎛 Inference Controls</div>', unsafe_allow_html=True)

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.00, max_value=1.00, value=0.25, step=0.05,
        help="Minimum confidence score for a detection to be shown.",
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.00, max_value=1.00, value=0.45, step=0.05,
        help="Non-maximum suppression IoU threshold. Lower = stricter.",
    )

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Project Specifications ─────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Project Specs</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card sidebar-spec-table">
        <div><strong>Classes</strong> &nbsp;·&nbsp; square (0), rectangle (1)</div>
        <div><strong>Square size</strong> &nbsp;·&nbsp; 80 cm × 80 cm (real-world)</div>
        <div><strong>Rect AR</strong> &nbsp;·&nbsp; 1.33 – 2.33 (non-square)</div>
        <div><strong>Framework</strong> &nbsp;·&nbsp; YOLOv11 Nano</div>
        <div><strong>Dataset</strong> &nbsp;·&nbsp; 15,000 synthetic images</div>
        <div><strong>Split</strong> &nbsp;·&nbsp; 70 / 20 / 10 %</div>
        <div><strong>Balance</strong> &nbsp;·&nbsp; 50 % square · 50 % rectangle</div>
        <div><strong>Inference</strong> &nbsp;·&nbsp; Apple MPS · Real-time</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Model path chip ────────────────────────────────────────────────────
    st.markdown(f"""
    <div style='font-size:0.65rem; color:#334155; font-family:"JetBrains Mono",monospace;
                word-break:break-all; line-height:1.5; padding: 0.3rem 0;'>
        {MODEL_PATH}
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown("""
<div style='margin-bottom: 1.5rem;'>
    <p class="hero-title">🎯 YOLOv11 Target Detector</p>
    <p class="hero-sub">
        Real-time two-class detection (square &amp; rectangle) · Apple Silicon MPS · Ultralytics YOLOv11n
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model load (with error handling)
# ---------------------------------------------------------------------------
model    = None
nc_model = 0
names_model: list[str] = []

if not MODEL_PATH.exists():
    st.error(
        f"**ONNX model not found.**\n\n"
        f"Expected path:\n```\n{MODEL_PATH}\n```\n\n"
        "**Troubleshooting checklist:**\n"
        "- ✅ Run the export command first: `python export_onnx.py`\n"
        "- ✅ Confirm `best.onnx` was created in `runs/detect/runs/detect/square_yolo11n_mps/weights/`\n"
        "- ✅ If the path differs, update `MODEL_PATH` at the top of `app.py`\n"
    )
    st.stop()

with st.spinner("Loading YOLOv11 ONNX model into memory…"):
    try:
        model, nc_model, names_model = load_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(
            f"**Failed to load ONNX model.**\n\n"
            f"Error: `{exc}`\n\n"
            "**Troubleshooting checklist:**\n"
            "- ✅ Run `pip install --upgrade ultralytics onnxruntime` to ensure dependencies\n"
            "- ✅ Verify `best.onnx` was exported without errors (re-run `export_onnx.py`)\n"
            "- ✅ Check Python version compatibility (3.9–3.13)\n"
        )
        st.stop()

# Warn if model class count doesn't match expected two-class setup
if nc_model != 2:
    st.warning(
        f"⚠️ **Class count mismatch**: model reports `nc={nc_model}` "
        f"but this app expects `nc=2` (square, rectangle). "
        f"Model names: `{names_model}`. "
        f"Please retrain on the two-class dataset before continuing."
    )


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_static, tab_webcam = st.tabs(["📷  Static Image Testing", "📹  Live Webcam Inference"])


# ============================================================================
# TAB 1 — Static Image Testing
# ============================================================================
with tab_static:

    # Upload widget
    st.markdown('<div class="section-title">📂 Upload an Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label="Drag & drop or click to upload",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        # Landing placeholder
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem 2rem; margin-top:1rem;">
            <div style="font-size:3rem; margin-bottom:0.8rem;">🖼️</div>
            <div style="font-size:1rem; color:#94a3b8; font-weight:500;">
                Upload a PNG, JPG, JPEG, or WebP image to begin detection
            </div>
            <div style="font-size:0.8rem; color:#475569; margin-top:0.5rem;">
                Bounding boxes will be color-coded:
                <span style="color:#00ff88; font-weight:600;">■ Neon Green = square</span>
                &nbsp;&nbsp;
                <span style="color:#00d2ff; font-weight:600;">■ Electric Blue = rectangle</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Decode uploaded image ──────────────────────────────────────────
        file_bytes   = np.frombuffer(uploaded_file.read(), np.uint8)
        original_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if original_bgr is None:
            st.error("Could not decode the uploaded image. Please try a different file.")
            st.stop()

        original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

        # ── Run inference ──────────────────────────────────────────────────
        with st.spinner("Running YOLOv11 inference…"):
            annotated_rgb, detections, inf_ms = run_inference(
                model, original_rgb, conf_threshold, iou_threshold
            )

        # ── 2-column image grid ────────────────────────────────────────────
        col_orig, col_det = st.columns(2, gap="medium")

        with col_orig:
            st.markdown('<div class="img-label">Original Image</div>', unsafe_allow_html=True)
            st.markdown('<div class="glass-card" style="padding:0.6rem;">', unsafe_allow_html=True)
            st.image(
                original_rgb,
                use_container_width=True,
                caption=f"{uploaded_file.name}  ·  {original_rgb.shape[1]}×{original_rgb.shape[0]} px",
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col_det:
            st.markdown('<div class="img-label">YOLOv11 Detection Output</div>', unsafe_allow_html=True)
            st.markdown('<div class="glass-card" style="padding:0.6rem;">', unsafe_allow_html=True)
            st.image(
                annotated_rgb,
                use_container_width=True,
                caption=f"conf≥{conf_threshold:.2f}  ·  IoU={iou_threshold:.2f}",
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Per-class counts ───────────────────────────────────────────────
        n_squares = sum(1 for d in detections if d["cls"] == 0)
        n_rects   = sum(1 for d in detections if d["cls"] == 1)
        n_total   = len(detections)
        max_conf  = max((d["conf"] for d in detections), default=0.0)
        fps_est   = 1000.0 / inf_ms if inf_ms > 0 else 0.0

        st.markdown('<div class="neon-divider" style="margin: 1rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📊 Detection Metrics</div>', unsafe_allow_html=True)

        m1, m2, m3, m4, m5, m6 = st.columns(6, gap="small")

        with m1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{inf_ms:.1f}</div>
                <div class="metric-label">Inference (ms)</div>
            </div>
            """, unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{fps_est:.1f}</div>
                <div class="metric-label">Est. FPS</div>
            </div>
            """, unsafe_allow_html=True)

        with m3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{n_total}</div>
                <div class="metric-label">Total Detected</div>
            </div>
            """, unsafe_allow_html=True)

        with m4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{n_squares}</div>
                <div class="metric-label">Squares Found</div>
            </div>
            """, unsafe_allow_html=True)

        with m5:
            st.markdown(f"""
            <div class="metric-box-blue">
                <div class="metric-value-blue">{n_rects}</div>
                <div class="metric-label">Rectangles Found</div>
            </div>
            """, unsafe_allow_html=True)

        with m6:
            conf_display = f"{max_conf:.3f}" if max_conf > 0 else "—"
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{conf_display}</div>
                <div class="metric-label">Max Confidence</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Detection table ────────────────────────────────────────────────
        if detections:
            st.markdown(
                '<div class="section-title" style="margin-top:1.2rem;">🔍 Bounding Box Details</div>',
                unsafe_allow_html=True,
            )
            rows_html = ""
            for i, det in enumerate(detections, 1):
                x1, y1, x2, y2 = [f"{v:.1f}" for v in det["xyxy"]]
                cls_id   = det["cls"]
                cls_name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
                color    = CLASS_COLORS_HEX.get(cls_id, "#e2e8f0")
                chip_cls = "class-chip-sq" if cls_id == 0 else "class-chip-rect"
                rows_html += f"""
                <div class="status-row">
                    <span class="status-key">
                        Detection #{i} &nbsp;·&nbsp;
                        <span class="{chip_cls}">{cls_name}</span>
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace; color:{color}; font-size:0.75rem;">
                        [{x1}, {y1}, {x2}, {y2}] &nbsp;|&nbsp; {det['conf']:.3f}
                    </span>
                </div>"""
            st.markdown(
                f'<div class="glass-card" style="padding:0.7rem 1rem;">{rows_html}</div>',
                unsafe_allow_html=True,
            )


# ============================================================================
# TAB 2 — Live Webcam Inference
# ============================================================================
with tab_webcam:

    # ── State badge ────────────────────────────────────────────────────────
    is_live = st.session_state.webcam_active
    badge   = '<span class="badge-live">● LIVE</span>' if is_live else '<span class="badge-stopped">◼ STOPPED</span>'
    st.markdown(
        f'<p style="font-size:1rem; font-weight:600; color:#e2e8f0; margin-bottom:0.8rem;">'
        f'Webcam Stream {badge}</p>',
        unsafe_allow_html=True,
    )

    # ── Start / Stop controls ──────────────────────────────────────────────
    ctrl_col, info_col = st.columns([1, 3], gap="medium")

    with ctrl_col:
        if not st.session_state.webcam_active:
            if st.button("▶  Start Live Stream", key="btn_start"):
                st.session_state.webcam_active = True
                st.rerun()
        else:
            if st.button("⏹  Stop Live Stream", key="btn_stop"):
                st.session_state.webcam_active = False
                _release_camera()
                st.rerun()

    with info_col:
        st.markdown("""
        <div class="glass-card" style="padding:0.7rem 1rem; font-size:0.78rem; color:#94a3b8; line-height:1.8;">
            <strong style="color:#e2e8f0;">Instructions:</strong><br>
            1. Click <em>Start Live Stream</em> to activate your MacBook's webcam.<br>
            2. Hold or place a target (square or rectangle) in front of the camera.<br>
            3. Bounding boxes: <span style="color:#00ff88; font-weight:600;">Green = square</span>
               &nbsp;·&nbsp; <span style="color:#00d2ff; font-weight:600;">Blue = rectangle</span>.<br>
            4. Adjust <strong>Confidence</strong> and <strong>IoU</strong> sliders in the sidebar live.<br>
            5. Click <em>Stop Live Stream</em> to release the camera when finished.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="neon-divider" style="margin: 0.8rem 0;"></div>', unsafe_allow_html=True)

    # ── Live inference loop ────────────────────────────────────────────────
    if st.session_state.webcam_active:

        # Open camera if not already open
        if st.session_state.cap is None:
            try:
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    raise RuntimeError(
                        "cv2.VideoCapture(0) returned an unopened capture object."
                    )
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                st.session_state.cap = cap
            except Exception as exc:
                st.session_state.webcam_active = False
                st.session_state.cap = None
                st.warning(
                    f"**Camera access failed.** `{exc}`\n\n"
                    "**Troubleshooting:**\n"
                    "- ✅ Grant camera permission to Terminal / your IDE in System Settings → Privacy & Security → Camera\n"
                    "- ✅ Ensure no other app (FaceTime, Zoom, etc.) is currently using the camera\n"
                    "- ✅ Try disconnecting and reconnecting an external webcam if applicable\n"
                )
                st.stop()

        cap = st.session_state.cap

        ret, frame_bgr = cap.read()

        if not ret:
            st.warning(
                "**Could not read a frame from the webcam.** "
                "The camera may have been disconnected. "
                "Click *Start Live Stream* again to reconnect."
            )
            st.session_state.webcam_active = False
            _release_camera()
            st.rerun()

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        annotated_rgb, detections, inf_ms = run_inference(
            model, frame_rgb, conf_threshold, iou_threshold
        )

        # ── Live frame display ─────────────────────────────────────────────
        frame_col, stats_col = st.columns([3, 1], gap="medium")

        with frame_col:
            st.markdown('<div class="img-label">Live Detection Feed</div>', unsafe_allow_html=True)
            frame_slot = st.empty()
            frame_slot.image(annotated_rgb, use_container_width=True)

        with stats_col:
            n_sq   = sum(1 for d in detections if d["cls"] == 0)
            n_rect = sum(1 for d in detections if d["cls"] == 1)
            n_det  = len(detections)
            max_conf = max((d["conf"] for d in detections), default=0.0)
            fps_est  = 1000.0 / inf_ms if inf_ms > 0 else 0.0

            st.markdown('<div class="section-title">Live Stats</div>', unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-box" style="margin-bottom:0.7rem;">
                <div class="metric-value">{fps_est:.1f}</div>
                <div class="metric-label">FPS (estimate)</div>
            </div>
            <div class="metric-box" style="margin-bottom:0.7rem;">
                <div class="metric-value">{inf_ms:.1f}</div>
                <div class="metric-label">Latency (ms)</div>
            </div>
            <div class="metric-box" style="margin-bottom:0.7rem;">
                <div class="metric-value">{n_sq}</div>
                <div class="metric-label">Squares Found</div>
            </div>
            <div class="metric-box-blue" style="margin-bottom:0.7rem;">
                <div class="metric-value-blue">{n_rect}</div>
                <div class="metric-label">Rectangles Found</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{'%.3f' % max_conf if max_conf > 0 else '—'}</div>
                <div class="metric-label">Max Confidence</div>
            </div>
            """, unsafe_allow_html=True)

            # Per-detection mini-list (class-colored text)
            if detections:
                st.markdown(
                    '<div class="section-title" style="margin-top:1rem;">Detections</div>',
                    unsafe_allow_html=True,
                )
                for i, det in enumerate(detections, 1):
                    cls_id   = det["cls"]
                    cls_name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
                    color    = CLASS_COLORS_HEX.get(cls_id, "#e2e8f0")
                    chip_cls = "class-chip-sq" if cls_id == 0 else "class-chip-rect"
                    st.markdown(f"""
                    <div style="font-size:0.73rem; font-family:'JetBrains Mono',monospace;
                                color:{color}; padding:0.2rem 0; border-bottom:
                                1px solid rgba(255,255,255,0.04);">
                        #{i} &nbsp;<span class="{chip_cls}">{cls_name}</span>
                        &nbsp;·&nbsp; {det['conf']:.3f}
                    </div>
                    """, unsafe_allow_html=True)

        # Yield control briefly then trigger the next frame rerun
        time.sleep(0.03)   # ~33 ms → target ~30 FPS
        st.rerun()

    else:
        # Not streaming — show placeholder
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:4rem 2rem; margin-top:0.5rem;">
            <div style="font-size:3.5rem; margin-bottom:1rem;">📹</div>
            <div style="font-size:1rem; color:#94a3b8; font-weight:500; margin-bottom:0.5rem;">
                Webcam stream is stopped
            </div>
            <div style="font-size:0.82rem; color:#475569;">
                Click <strong style="color:#00ff88;">▶ Start Live Stream</strong> above to activate real-time detection<br>
                <span style="font-size:0.75rem; margin-top:0.4rem; display:block;">
                    Boxes will appear in
                    <span style="color:#00ff88;">■ Green</span> for squares and
                    <span style="color:#00d2ff;">■ Blue</span> for rectangles
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
