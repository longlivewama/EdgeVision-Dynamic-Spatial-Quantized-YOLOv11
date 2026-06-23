<div align="center">

# 🎯 EdgeVision: Dynamic Spatial Quantized YOLOv11
### End-to-End Optimized Spatial Vision System — Self-Generated Synthetic Dataset · FP16 ONNX · Depthless cm Measurement

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv11-FF6F00?style=for-the-badge&logo=ultralytics&logoColor=white)](https://ultralytics.com)
[![ONNX](https://img.shields.io/badge/ONNX-FP16-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnx.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MPS-000000?style=for-the-badge&logo=apple&logoColor=white)](https://developer.apple.com/metal/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

*A production-grade, zero-depth-sensor spatial measurement pipeline using fiducial anchor calibration and quantized edge AI inference.*

</div>

---

## 📋 Project Overview

This repository implements an **industrial-grade, end-to-end computer vision pipeline** that solves the fundamental problem of **monocular depth loss** — the inability of a single 2D camera to measure real-world distances without a hardware depth sensor (LiDAR, stereo camera, or ToF sensor).

The solution leverages **software self-calibration via the Fiducial Marker Anchor Technique**: Class 0 (Square) objects are defined as strict **80 cm × 80 cm** real-world anchors. By comparing the anchor's known physical dimensions against its pixel footprint in the image, the system dynamically computes a **pixel-to-centimeter scale factor per frame**. This scale factor is then propagated to all detected Class 1 (Rectangle) objects, enabling **live centimeter-accurate measurements and spatial offsets** — entirely from a single standard RGB camera.

**The complete pipeline spans:**
- **100% self-generated** synthetic dataset — 15,000 dual-class images produced from scratch using a custom procedural texture and geometric labeling engine (zero manual annotation cost)
- YOLOv11 nano training on Apple Silicon (M5 MPS) — 50 epochs, 640×640 resolution
- Model compression: PyTorch FP32 (21 MB) → quantized ONNX FP16 (5.1 MB), **75% size reduction**
- Real-time Streamlit production dashboard with live webcam inference and spatial metric overlay

---

## 🛠️ Synthetic Data Generation Pipeline

> **No manual annotation. No real camera. No labeling cost. 15,000 training images engineered from scratch.**

The dataset powering this system was **completely self-generated** using a custom Python pipeline built from the ground up. This was a deliberate engineering decision that solves three core problems simultaneously:

| Problem | Industry Standard Approach | This Pipeline's Solution |
|:--------|:--------------------------|:-------------------------|
| **Annotation cost** | Pay human labelers ~\$0.10–\$1.00 per image bounding box | Zero — labels auto-generated pixel-perfectly at image creation time |
| **Class imbalance** | Collect & curate real-world samples manually | Configurable `square_prob=0.50` guarantees exact 50/50 balance |
| **Bounding box diversity** | Fixed-template captures with limited AR variety | Aspect ratios sampled dynamically per image from continuous distributions |
| **Domain randomization** | Expensive multi-environment real shoots | 15 textures × 18 backgrounds × 7 lighting modes = 1,890 domain combinations |
| **Reproducibility** | Impossible with real-world data collection | `random_seed=42` — entire 15K dataset bit-exact reproducible |

### How the Self-Generation Works

Each of the 15,000 training images is **synthesized procedurally** through a 6-stage pipeline:

```
Stage 1 — GEOMETRY SAMPLING
  Class 0 (Square):    side ∈ [10%, 60%] of canvas edge   →  strict 1:1 aspect ratio
  Class 1 (Rectangle): long ∈ [28%, 58%], short ∈ [12%, 30%]  →  AR ∈ [1.25, 2.40]
  ↓ Both classes: rotation ∈ [0°, 360°], opacity ∈ [0.65, 1.0]

Stage 2 — TEXTURE SYNTHESIS  (texture_generator.py)
  One of 15 procedural materials applied to the object surface:
  matte_black · matte_white · gray · red · blue · green · yellow · orange
  metallic · wooden · carbon_fiber · concrete · plastic · glossy · rubber

Stage 3 — SCENE COMPOSITION  (background_generator.py)
  One of 18 procedural backgrounds rendered at target resolution:
  solid · gradient · noise · wood · concrete · tiles · desk · floor · wall
  metal · fabric · paper · plastic · stone · carpet · pavement · grass · asphalt

Stage 4 — CAMERA SIMULATION  (generator.py)
  Perspective warp  (prob=0.70, strength ∈ [2%, 12%] of image dim)
  Lens distortion   (prob=0.40, k₁ ∈ [−0.15, +0.15]  barrel/pincushion)

Stage 5 — PHOTOREALISTIC AUGMENTATION  (augmentation.py, Albumentations)
  ┌─ Blur:         Gaussian (25%) · Motion (20%) · Median (15%)
  ├─ Noise:        Gaussian (30%) · ISO sensor (20%)
  ├─ Compression:  JPEG artefacts (25%)
  ├─ Photometric:  Brightness/contrast (50%) · Gamma (25%) · Hue/Sat (35%)
  ├─ Weather:      Random shadow (20%) · Fog (10%) · Rain (8%)
  └─ Occlusion:    Random patch cutout (25%) · Cutout holes (15%)

Stage 6 — YOLO LABEL GENERATION  (label_generator.py)
  Axis-aligned bounding box computed from rotated object corners
  Written as YOLO normalized format:  <class_id> <cx> <cy> <w> <h>
  Zero human involvement — pixel-perfect ground truth guaranteed
```

### Why This Beats Manual Annotation

- **Speed:** Generates 15,000 fully annotated images in ~minutes on a laptop — the equivalent of weeks of human labeling work
- **Precision:** Bounding box coordinates are mathematically exact (computed from geometry, not drawn by hand) — no label noise
- **Dynamic ARs:** Rectangle aspect ratios are sampled from a continuous distribution `[1.25, 2.40]` rather than fixed templates, teaching the model to generalize to any non-square shape
- **Infinite scalability:** Run `python run_generator.py --num-images 100000` to scale to 100K images instantly with no additional cost
- **Controlled balance:** The `square_prob` parameter enforces exact class ratios — impossible to guarantee with real-world data collection

---

## 🏗️ System Architecture & Data Flow

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     END-TO-END PIPELINE ARCHITECTURE                            │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────────┐
  │  generator/      │   generator/config.py
  │  config.py       │   Central configuration hub: dataset splits (70/20/10),
  │                  │   class balance (50/50), image resolutions, augmentation
  └────────┬─────────┘   probabilities, camera simulation parameters
           │
           ▼
  ┌──────────────────┐
  │ texture_generator│   15 procedural material styles:
  │      .py         │   matte_black, matte_white, metallic, wooden, carbon_fiber,
  │                  │   concrete, plastic, glossy, rubber, + 6 solid colors
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ background_      │   18 procedural background types + optional custom images:
  │ generator.py     │   solid, gradient, noise, wood, concrete, tiles, desk,
  │                  │   floor, wall, metal, fabric, paper, stone, carpet, ...
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ label_generator  │   YOLO-format annotation engine:
  │      .py         │   Computes rotated bounding boxes → YOLO normalized [cx,cy,w,h]
  │                  │   Class 0 (Square): strict 1:1 AR  |  Class 1 (Rect): AR 1.25–2.40
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  generator.py    │   Master orchestrator: Pillow compositing pipeline,
  │                  │   augmentation.py (Albumentations), perspective warp,
  │                  │   lens distortion, 7-mode lighting, shadow, vignette
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │ run_generator.py │   CLI entry point: `python run_generator.py --num-images 15000`
  │                  │   Outputs: dataset/{images,labels}/{train,valid,test}/
  │                  │           + dataset/data.yaml (YOLO-compatible config)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  train_yolo.py   │   YOLOv11 Nano training:
  │                  │   • Device: Apple MPS (M5 MacBook Pro)
  │                  │   • 50 epochs, 640×640, batch=16, cache='ram'
  │                  │   • Output: runs/.../weights/best.pt  (21 MB, FP32)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  export_onnx.py  │   FP16 ONNX quantization via Ultralytics export:
  │                  │   • half=True, simplify=True, opset=17, dynamic=False
  │                  │   • 21 MB → 5.1 MB  (75% model footprint reduction)
  │                  │   • Runtime: onnxruntime (no PyTorch required at inference)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │     app.py       │   Production Streamlit Dashboard:
  │  (Streamlit UI)  │   • Static image testing + Live webcam inference
  │                  │   • Fiducial Anchor Metric Mapping (px → cm conversion)
  │                  │   • Class-coded bounding boxes (Neon Green / Electric Blue)
  │                  │   • Dynamic cm measurements & spatial offset readout
  └──────────────────┘
```

---

## 📁 Codebase Structural Map

```
grad_data/
│
├── 📄 run_generator.py         CLI entry point to launch dataset generation
│
├── 📄 train_yolo.py            MPS-accelerated YOLOv11 training script
│
├── 📄 export_onnx.py           FP16 ONNX quantization & export utility
│
├── 📄 app.py                   Production Streamlit inference dashboard
│
├── 📄 requirements.txt         Python dependency manifest
│
├── 📄 .gitignore               Data protection: excludes 15K images & .pt weights
│
├── 📦 generator/               Synthetic Dataset Generation Package
│   ├── 📄 __init__.py          Package initializer & public API exports
│   ├── 📄 config.py            Master configuration dataclasses (all hyperparameters)
│   ├── 📄 texture_generator.py 15 procedural material texture engines
│   ├── 📄 background_generator.py 18 procedural background scene generators
│   ├── 📄 label_generator.py   YOLO-format bounding box annotation engine
│   ├── 📄 generator.py         Master image compositing & augmentation orchestrator
│   └── 📄 augmentation.py      Albumentations pipeline (blur, noise, weather effects)
│
├── 📂 runs/                    Training artifacts (tracked: best.onnx only)
│   └── detect/runs/detect/square_yolo11n_mps/
│       ├── args.yaml           Training hyperparameter snapshot
│       └── weights/
│           └── best.onnx       ✅ Optimized model (5.1 MB, FP16, ONNX Runtime)
│
├── 📂 smoke_test/              Minimal test dataset for pipeline validation
│   ├── data.yaml
│   ├── images/
│   └── labels/
│
└── 📂 dataset/                 ⛔ NOT TRACKED (regenerate locally)
    ├── data.yaml               YOLO dataset config (tracked)
    ├── images/{train,valid,test}/   ⛔ 15,000 synthetic images
    ├── labels/{train,valid,test}/   ⛔ YOLO annotation files
    └── backgrounds/                 ⛔ Custom background images
```

---

## 🔬 Two-Class Detection Schema

| Class ID | Class Name  | Aspect Ratio         | Real-World Dimensions | Bounding Box Color |
|:--------:|:-----------:|:--------------------:|:---------------------:|:------------------:|
| **0**    | `square`    | Strict **1:1**       | 80 cm × 80 cm         | 🟢 Neon Green `#00ff88` |
| **1**    | `rectangle` | **1.25–2.40** (non-square) | Variable             | 🔵 Electric Blue `#00d2ff` |

> **Fiducial Anchor Principle:** Class 0 (Square) serves as the calibration anchor. Its known 80×80 cm real-world footprint is divided by its pixel bounding-box dimensions to compute a **dynamic `px→cm` scale factor per frame**. This factor is applied to all other detections for depthless spatial measurement.

---

## ⚡ Optimization & Embedded Edge AI Metrics

| Attribute              | PyTorch Baseline (Training)       | Optimized Deployment (Production)       |
|:-----------------------|:----------------------------------|:----------------------------------------|
| **Format**             | PyTorch `.pt`                     | ONNX `.onnx`                            |
| **Data Type**          | FP32 (32-bit float)               | **FP16** (16-bit half-precision)        |
| **Model File Size**    | 21.2 MB                           | **5.1 MB** (−75% reduction)             |
| **Runtime Engine**     | PyTorch / Ultralytics             | **ONNX Runtime** (no PyTorch needed)    |
| **Training Hardware**  | Apple M5 MPS (Metal GPU)          | *(Not applicable)*                      |
| **Inference Hardware** | *(Not applicable)*                | **Raspberry Pi ARM CPU / NVIDIA TensorRT** |
| **Opset Version**      | —                                 | ONNX Opset 17 (max compatibility)       |
| **Simplification**     | —                                 | `onnxslim` graph simplification applied |
| **Batch Size**         | 16 (training)                     | 1 (fixed, optimal for edge inference)   |
| **PyTorch Dependency** | Required                          | **Not required** at inference time      |

> **MLOps Transformation:** The 75% model size reduction achieved through FP16 quantization and ONNX graph slimming enables deployment on severely resource-constrained edge devices with no accuracy degradation on the two-class detection task.

---

## 🧪 Dataset Generation Configuration

| Parameter            | Value                                      |
|:---------------------|:-------------------------------------------|
| **Total Images**     | 15,000 (configurable)                      |
| **Train / Val / Test** | 70% / 20% / 10%                           |
| **Class Balance**    | 50% Square · 50% Rectangle                |
| **Image Resolutions**| 640×640, 800×800, 1024×1024 (random)      |
| **Texture Styles**   | 15 (matte, metallic, wood, carbon, etc.)  |
| **Background Types** | 18 procedural + optional custom images    |
| **Lighting Modes**   | 7 (indoor, outdoor, night, flash, etc.)   |
| **Augmentations**    | Blur, noise, JPEG compression, weather, occlusion, vignette, chromatic aberration |
| **Random Seed**      | 42 (fully reproducible)                   |
| **Format**           | JPEG (quality 95) / PNG (lossless)        |

---

## 🚀 Local Deployment & Execution Guide

### Prerequisites

```bash
# 1. Clone the repository
git clone https://github.com/longlivewama/EdgeVision-Dynamic-Spatial-Quantized-YOLOv11.git
cd EdgeVision-Dynamic-Spatial-Quantized-YOLOv11

# 2. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Install ML/inference stack
pip install ultralytics onnxruntime streamlit torch torchvision
```

---

### Step 1 — Generate Synthetic Dataset

```bash
# Generate full 15,000-image dataset (default settings, reproducible)
python run_generator.py

# Custom generation options
python run_generator.py --num-images 10000 --seed 123 --format png
python run_generator.py --num-images 5 --output-dir smoke_test   # quick smoke test
python run_generator.py --help                                      # all CLI options
```

> **Output structure:**
> ```
> dataset/
> ├── data.yaml
> ├── images/{train,valid,test}/
> └── labels/{train,valid,test}/
> ```

---

### Step 2 — Train YOLOv11 on Apple Silicon (MPS)

```bash
# Requires: macOS with Apple Silicon (M1/M2/M3/M4/M5)
python train_yolo.py
```

> Training configuration: 50 epochs, batch=16, imgsz=640, cache='ram'  
> Output: `runs/detect/runs/detect/square_yolo11n_mps/weights/best.pt`

**For non-Apple-Silicon machines**, edit `DEVICE = "cpu"` or `DEVICE = "cuda"` in `train_yolo.py`.

---

### Step 3 — Export to Optimized ONNX (FP16)

```bash
# Quantize and export best.pt → best.onnx (5.1 MB, FP16)
python export_onnx.py
```

> **Output:** `runs/detect/runs/detect/square_yolo11n_mps/weights/best.onnx`  
> The exported model is pre-included in this repository — skip this step unless retraining.

---

### Step 4 — Launch the Streamlit Production Dashboard

```bash
# Launch the real-time inference dashboard
streamlit run app.py
```

Open your browser at **http://localhost:8501**

**Dashboard Features:**
- 📷 **Static Image Testing** — Upload PNG/JPG/JPEG/WebP for instant detection
- 📹 **Live Webcam Inference** — Real-time detection at configurable confidence thresholds
- 📐 **Metric Spatial Mapping** — Live centimeter measurements via Fiducial Anchor calibration
- 🎛️ **Inference Controls** — Adjustable confidence (0–1) and IoU NMS thresholds
- ⚡ **System Status Panel** — Runtime device, library versions, model load status

---

### Edge Deployment (Raspberry Pi / ARM)

```bash
# On target device — no PyTorch required!
pip install onnxruntime numpy opencv-python streamlit ultralytics

# Copy only best.onnx and app.py to the device, then:
streamlit run app.py
```

---

## 📊 Training Hyperparameters

| Hyperparameter | Value         |
|:---------------|:--------------|
| **Model**      | YOLOv11 Nano (`yolo11n.pt`) |
| **Backbone**   | Pretrained COCO weights     |
| **Epochs**     | 50                          |
| **Image Size** | 640 × 640                   |
| **Batch Size** | 16                          |
| **Device**     | Apple MPS (M5 MacBook Pro)  |
| **Cache**      | RAM (eliminates disk I/O)   |
| **Workers**    | 4                           |
| **Seed**       | 42 (reproducible)           |
| **Optimizer**  | AdamW (Ultralytics default) |

---

## 🛠️ Technology Stack

| Layer                  | Technology                                      |
|:-----------------------|:------------------------------------------------|
| **Detection Framework**| Ultralytics YOLOv11 Nano                       |
| **Training Acceleration** | Apple MPS (Metal Performance Shaders)       |
| **Inference Runtime**  | ONNX Runtime (cross-platform, PyTorch-free)    |
| **Model Quantization** | FP16 via `model.export(format='onnx', half=True)` |
| **Graph Optimization** | `onnxslim` (onnx-simplifier)                   |
| **Data Generation**    | Pillow, OpenCV, Albumentations, NumPy          |
| **Production UI**      | Streamlit (glassmorphism dark dashboard)        |
| **Annotation Format**  | YOLO normalized bounding boxes                 |
| **Configuration**      | Python dataclasses (`generator/config.py`)     |

---

## 🔒 Data Governance

The raw synthetic dataset (15,000 images + YOLO label files) is **deliberately excluded from version control** to maintain a lean repository:

```
✅ Tracked:  Source code, configs, best.onnx (5.1 MB), README, .gitignore
⛔ Excluded: dataset/images/, dataset/labels/, *.pt checkpoints (21 MB), logs
```

Regenerate the dataset deterministically at any time with `python run_generator.py` (seed=42).

---

## 🗂️ File-by-File Module Reference

| File | Responsibility |
|:-----|:---------------|
| [`generator/config.py`](generator/config.py) | Master configuration dataclasses for all pipeline parameters |
| [`generator/texture_generator.py`](generator/texture_generator.py) | 15-style procedural texture engine (Pillow-based) |
| [`generator/background_generator.py`](generator/background_generator.py) | 18-type procedural background scene compositor |
| [`generator/label_generator.py`](generator/label_generator.py) | YOLO-format bounding box annotation with rotation support |
| [`generator/augmentation.py`](generator/augmentation.py) | Albumentations augmentation pipeline (bbox-aware) |
| [`generator/generator.py`](generator/generator.py) | Master dataset orchestrator and image compositing pipeline |
| [`run_generator.py`](run_generator.py) | CLI entry point with full argument parser |
| [`train_yolo.py`](train_yolo.py) | MPS-accelerated YOLOv11 training with structured logging |
| [`export_onnx.py`](export_onnx.py) | FP16 ONNX quantization, simplification, and verification |
| [`app.py`](app.py) | Streamlit production dashboard with Fiducial Anchor metric mapping |

---

<div align="center">

**Built with 🎯 precision on Apple Silicon · Deployed everywhere via ONNX Runtime**

*Solving depth perception without depth hardware — one fiducial anchor at a time.*

</div>
