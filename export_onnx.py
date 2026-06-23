#!/usr/bin/env python3
"""
export_onnx.py — Export the trained YOLOv11 model to FP16-quantized ONNX format.
==================================================================================
Run once after training completes:

    python export_onnx.py

Output
------
Writes  best.onnx  next to  best.pt  at:
    runs/detect/runs/detect/square_yolo11n_mps/weights/best.onnx

The resulting file is ready for:
  • Streamlit app.py  (Ultralytics YOLO() loads .onnx natively via ONNXRuntime)
  • Raspberry Pi / edge deployment  (onnxruntime, no PyTorch required)

Notes on half=True
------------------
FP16 ONNX export is supported on CUDA GPUs and Apple MPS when exporting via
the Ultralytics export pipeline.  On pure CPU-only machines the ONNX graph
is still written in FP16 storage, but ONNXRuntime on ARM / x86 will
automatically up-cast to FP32 at inference time — so the file is always valid.

Dependencies (already in your environment):
    pip install ultralytics onnx onnxruntime
"""

from pathlib import Path
from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────────────────────
PT_PATH   = Path(
    "/Users/wama/Documents/grad_data"
    "/runs/detect/runs/detect/square_yolo11n_mps/weights/best.pt"
)
ONNX_PATH = PT_PATH.with_suffix(".onnx")   # same dir, best.onnx

# ── Pre-flight check ──────────────────────────────────────────────────────────
if not PT_PATH.exists():
    raise FileNotFoundError(
        f"\n[ERROR] PyTorch weights not found at:\n  {PT_PATH}\n"
        "Make sure training has completed and best.pt exists before exporting."
    )

# ── Export ────────────────────────────────────────────────────────────────────
print(f"[INFO] Loading  : {PT_PATH}")
model = YOLO(str(PT_PATH))

print("[INFO] Exporting to ONNX (FP16)…")
export_path = model.export(
    format="onnx",
    half=True,        # FP16 quantization — halves model size, retains accuracy
    dynamic=False,    # fixed batch-size=1 (optimal for single-image inference)
    simplify=True,    # run onnx-simplifier to clean the compute graph
    opset=17,         # opset 17 = widest ONNXRuntime compatibility
)

# ── Verify output ─────────────────────────────────────────────────────────────
out = Path(export_path)
if out.exists():
    size_mb = out.stat().st_size / (1024 ** 2)
    print(f"\n[OK]  ONNX model saved  → {out}")
    print(f"      File size          : {size_mb:.2f} MB")
    print(f"\n[OK]  app.py MODEL_PATH is already set to:\n      {ONNX_PATH}")
    print("\nYou can now run:  streamlit run app.py")
else:
    print(f"[WARN] Export returned '{export_path}' but file not found at expected path.")
    print(f"       Check the weights/ directory manually.")
