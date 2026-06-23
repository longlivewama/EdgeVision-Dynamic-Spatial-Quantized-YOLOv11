"""
train_yolo.py — Production-ready YOLOv11 training script for Apple Silicon (MPS).
====================================================================================
Trains a YOLOv11 nano model on the synthetic 'square' dataset using Apple's
Metal Performance Shaders (MPS) GPU backend via the Ultralytics library.

Features:
    - MPS hardware acceleration (Apple Silicon GPU)
    - RAM image caching to eliminate disk I/O bottlenecks
    - Structured logging (console + file)
    - Automatic verification and reporting of output weight paths
    - Graceful error handling with informative messages

Usage:
    python train_yolo.py

Requirements:
    pip install ultralytics

Output:
    - Trained weights:   runs/detect/<run_name>/weights/best.pt
    - Last checkpoint:   runs/detect/<run_name>/weights/last.pt
    - Training log:      training.log
"""

from __future__ import annotations

import logging
import platform
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Logging — set up before any other imports so all output is captured
# ---------------------------------------------------------------------------

LOG_FILE = Path("training.log")

def _setup_logging() -> logging.Logger:
    """Configure structured console + file logging."""
    fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
        ],
    )
    return logging.getLogger("yolo_trainer")

logger = _setup_logging()


# ---------------------------------------------------------------------------
# Configuration — edit these constants to change training behaviour
# ---------------------------------------------------------------------------

# Absolute path to the YOLO dataset config
DATA_YAML       = Path("/Users/wama/Documents/grad_data/dataset/data.yaml")

# Pre-trained model weights (YOLOv11 nano — fastest, good accuracy baseline)
MODEL_WEIGHTS   = "yolo11n.pt"

# Hardware device: 'mps' = Apple Silicon GPU, 'cpu' = CPU fallback
DEVICE          = "mps"

# Training hyperparameters
EPOCHS          = 50
IMAGE_SIZE      = 640
BATCH_SIZE      = 16

# Data loading
WORKERS         = 4
CACHE           = "ram"     # load all images into RAM — maximises GPU utilisation

# Experiment name (results saved under runs/detect/<PROJECT>/<NAME>)
PROJECT         = "runs/detect"
RUN_NAME        = "square_yolo11n_mps"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_prerequisites() -> None:
    """
    Validate environment and paths before starting training.
    Exits with a descriptive message if anything is misconfigured.
    """
    logger.info("=" * 64)
    logger.info("  YOLOv11 Training Script — Apple Silicon (MPS)")
    logger.info("=" * 64)

    # Python version
    py_ver = platform.python_version()
    logger.info("Python version  : %s", py_ver)
    logger.info("Platform        : %s %s", platform.system(), platform.machine())

    # Ultralytics
    try:
        import ultralytics
        logger.info("Ultralytics     : %s", ultralytics.__version__)
    except ImportError:
        logger.error(
            "Ultralytics is not installed. Run:  pip install ultralytics"
        )
        sys.exit(1)

    # MPS availability check (PyTorch)
    try:
        import torch
        logger.info("PyTorch         : %s", torch.__version__)
        if DEVICE == "mps":
            if not torch.backends.mps.is_available():
                logger.warning(
                    "MPS is NOT available on this system. "
                    "Falling back to CPU. Training will be slower."
                )
                # Patch the global so training uses CPU gracefully
                globals()["DEVICE"] = "cpu"
            elif not torch.backends.mps.is_built():
                logger.warning(
                    "PyTorch was not built with MPS support. "
                    "Falling back to CPU."
                )
                globals()["DEVICE"] = "cpu"
            else:
                logger.info("MPS device      : ✓ available and built")
    except ImportError:
        logger.error("PyTorch is not installed (required by Ultralytics).")
        sys.exit(1)

    # Dataset config
    if not DATA_YAML.exists():
        logger.error(
            "data.yaml not found at: %s\n"
            "  → Run the dataset generator first:  python run_generator.py",
            DATA_YAML,
        )
        sys.exit(1)
    logger.info("data.yaml       : %s  ✓", DATA_YAML)

    # Verify split directories exist
    dataset_root = DATA_YAML.parent
    for split in ("images/train", "images/valid"):
        split_dir = dataset_root / split
        if not split_dir.exists() or not any(split_dir.iterdir()):
            logger.error(
                "Expected split directory is missing or empty: %s",
                split_dir,
            )
            sys.exit(1)
        count = sum(1 for _ in split_dir.iterdir())
        logger.info("%-16s: %s  (%d files)", split, split_dir, count)

    logger.info("=" * 64)


def _locate_weights(run_dir: Path) -> dict[str, Path]:
    """
    Search for best.pt and last.pt under the run output directory.

    Args:
        run_dir: The experiment output directory returned by Ultralytics.

    Returns:
        Dict with keys 'best' and 'last' mapping to absolute Paths.
    """
    weights_dir = run_dir / "weights"
    results: dict[str, Path] = {}

    for name in ("best", "last"):
        candidate = weights_dir / f"{name}.pt"
        if candidate.exists():
            results[name] = candidate.resolve()
        else:
            # Fallback: search the entire run directory
            matches = list(run_dir.rglob(f"{name}.pt"))
            if matches:
                results[name] = matches[0].resolve()

    return results


def _print_results(weights: dict[str, Path], elapsed: float) -> None:
    """Print a structured post-training summary."""
    logger.info("=" * 64)
    logger.info("  Training complete!")
    logger.info("  Total time : %.1f minutes", elapsed / 60)
    logger.info("=" * 64)

    if weights.get("best"):
        logger.info("  ✓ Best weights  : %s", weights["best"])
    else:
        logger.warning("  ✗ best.pt NOT found — check run output directory")

    if weights.get("last"):
        logger.info("  ✓ Last weights  : %s", weights["last"])
    else:
        logger.warning("  ✗ last.pt NOT found — check run output directory")

    logger.info("=" * 64)

    # Ready-to-use inference commands
    if weights.get("best"):
        logger.info("  Run inference:")
        logger.info(
            "    yolo detect predict model=%s source=<your_image.jpg>",
            weights["best"],
        )
        logger.info(
            "    yolo detect val model=%s data=%s",
            weights["best"],
            DATA_YAML,
        )
    logger.info("  Training log saved to: %s", LOG_FILE.resolve())
    logger.info("=" * 64)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train() -> None:
    """
    Load the YOLOv11 model and run training.

    Raises:
        SystemExit: On unrecoverable configuration or runtime errors.
    """
    _check_prerequisites()

    # Import here (after prerequisite checks) so errors are user-friendly
    from ultralytics import YOLO

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    logger.info("Loading model   : %s", MODEL_WEIGHTS)
    try:
        model = YOLO(MODEL_WEIGHTS)
    except Exception as exc:
        logger.error(
            "Failed to load model '%s': %s\n"
            "  → Ensure you have an internet connection for the first download,\n"
            "    or place the .pt file in the current directory.",
            MODEL_WEIGHTS, exc,
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    logger.info("Starting training on device: %s", DEVICE)
    logger.info(
        "Config: epochs=%d  imgsz=%d  batch=%d  workers=%d  cache=%s",
        EPOCHS, IMAGE_SIZE, BATCH_SIZE, WORKERS, CACHE,
    )

    start_time = time.time()

    try:
        results = model.train(
            # ---- Dataset ------------------------------------------------
            data        = str(DATA_YAML),

            # ---- Hardware -----------------------------------------------
            device      = DEVICE,          # 'mps' = Apple Silicon GPU

            # ---- Hyperparameters ----------------------------------------
            epochs      = EPOCHS,
            imgsz       = IMAGE_SIZE,
            batch       = BATCH_SIZE,

            # ---- Data loading -------------------------------------------
            workers     = WORKERS,
            cache       = CACHE,           # 'ram' = load all images into memory

            # ---- Experiment tracking ------------------------------------
            project     = PROJECT,
            name        = RUN_NAME,

            # ---- Reproducibility ----------------------------------------
            seed        = 42,

            # ---- Logging ------------------------------------------------
            verbose     = True,
        )

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user (Ctrl+C).")
        sys.exit(0)

    except Exception as exc:
        logger.error("Training failed with an unexpected error:", exc_info=True)
        logger.error(
            "Troubleshooting tips:\n"
            "  1. MPS out-of-memory → reduce batch size:  BATCH_SIZE = 8\n"
            "  2. Import errors     → pip install --upgrade ultralytics\n"
            "  3. data.yaml issues  → verify paths inside %s",
            DATA_YAML,
        )
        sys.exit(1)

    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # Locate and verify output weights
    # ------------------------------------------------------------------
    try:
        # Ultralytics stores the save directory on the results object
        save_dir = Path(results.save_dir)
        logger.info("Run output directory: %s", save_dir.resolve())
    except AttributeError:
        # Fallback: derive from project/name convention
        save_dir = Path(PROJECT) / RUN_NAME
        logger.warning(
            "Could not read save_dir from results object. "
            "Falling back to: %s",
            save_dir,
        )

    weights = _locate_weights(save_dir)

    if not weights:
        logger.error(
            "No weight files found under: %s\n"
            "  → Training may have completed with errors. "
            "Check the Ultralytics logs above.",
            save_dir,
        )

    _print_results(weights, elapsed)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
