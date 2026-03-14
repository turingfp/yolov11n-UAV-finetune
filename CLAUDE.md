# CLAUDE.md — YOLOv11n UAV Finetune

## Project Overview

This repository contains a **YOLOv11n model finetuned for UAV/drone detection**, optimized for edge deployment. The model detects three classes of aerial vehicles in images and video.

### Detected Classes
| ID | Label   | Validation mAP50 |
|----|---------|-----------------|
| 0  | dj-air3 | 96.8%           |
| 1  | uav     | 80.1%           |
| 2  | UAV     | (variant label) |

> Note: `uav` and `UAV` are treated as separate classes in the fine-tuned model (case-sensitive), though they represent the same real-world object. This is a dataset artifact.

---

## Repository Structure

```
yolov11n-UAV-finetune/
├── train.py                        # Training script (Ultralytics API)
├── validation.py                   # Validation/metrics script
├── video_inference.py              # ONNX-based video inference pipeline
├── requirements.txt                # Python dependencies
├── config.json                     # COCO class label map (legacy, pre-finetune)
├── preprocessor.json               # Image preprocessing config (640px, rescale)
├── yolov11n-UAV-finetune.pt        # Finetuned PyTorch weights
├── yolov11n-UAV-finetune.onnx      # Finetuned ONNX weights (for deployment)
├── anduril_swarm.mp4               # Input demo video
├── anduril_swarm_detections.mp4    # Output demo video with bounding boxes
└── runs/
    └── detect/
        └── train2/                 # Training artifacts
            ├── args.yaml           # Full training hyperparameters
            ├── results.csv         # Per-epoch metrics log
            ├── weights/
            │   ├── best.pt         # Best checkpoint (PyTorch)
            │   ├── best.onnx       # Best checkpoint (ONNX)
            │   └── last.pt         # Final epoch checkpoint
            └── *.png               # Training plots (PR curve, confusion matrix, etc.)
```

---

## Key Files

### `train.py`
Trains the model using the [Ultralytics](https://docs.ultralytics.com/) YOLO API. Expects a dataset YAML at `/workspace/UAV-3/data.yaml`.

```python
model = YOLO("yolo11n.pt")
model.train(data="/workspace/UAV-3/data.yaml", epochs=100, imgsz=640, device="0")
```

**Important**: The dataset path `/workspace/UAV-3/data.yaml` is a container-absolute path used during original training. Update this path for your environment before re-running.

### `validation.py`
Runs validation on the best checkpoint. Also uses `/workspace/` paths — update accordingly.

```python
model = YOLO("/workspace/runs/detect/train/weights/best.pt")
metrics = model.val(data="/workspace/UAV-3/data.yaml", split="val", imgsz=640, batch=16, device=0)
```

Outputs mAP50, mAP50-95, and per-class metrics.

### `video_inference.py`
Production inference script. Uses **ONNX Runtime** directly (not Ultralytics) — no GPU required.

**Pipeline:**
1. Load `config.json` and `preprocessor.json`
2. Load `yolov11n-UAV-finetune.onnx` via `onnxruntime`
3. For each frame: preprocess → infer → postprocess → NMS → draw → write
4. Output: `anduril_swarm_detections.mp4`

**Key parameters in `postprocess_output()`:**
- `conf_threshold=0.2` (20% confidence, hardcoded in the call)
- `iou_threshold=0.45` for NMS

### `preprocessor.json`
Controls frame preprocessing for ONNX inference:
- `pad_size: 640` — target resolution
- `rescale_factor: 0.00392...` — equivalent to dividing by 255 (normalizes to [0, 1])
- Resize preserving aspect ratio, then center-pad to 640×640

### `config.json`
Contains the original COCO 80-class label map. **This is not used for the fine-tuned classes.** The fine-tuned class names (`dj-air3`, `uav`, `UAV`) are hardcoded in `video_inference.py:50-54`. This file is loaded but only its structure is referenced.

---

## Training Configuration (from `runs/detect/train2/args.yaml`)

| Parameter       | Value        |
|-----------------|--------------|
| Base model      | `yolo11n.pt` |
| Dataset         | UAV-3        |
| Epochs          | 100          |
| Image size      | 640×640      |
| Batch size      | 16           |
| Optimizer       | auto (SGD)   |
| LR (initial)    | 0.01         |
| LR (final)      | 0.01         |
| Momentum        | 0.937        |
| Weight decay    | 0.0005       |
| Warmup epochs   | 3            |
| AMP (mixed precision) | True   |
| Mosaic augmentation | 1.0     |
| Flip LR         | 0.5          |
| Close mosaic last N epochs | 10 |
| IOU threshold   | 0.7          |
| Max detections  | 300          |

**Training converged well**: mAP50 reached ~0.989 by epoch 75–77 and stabilized.

---

## Dataset

- **Source**: [Roboflow Universe — uav-detection-blxxz](https://universe.roboflow.com/uavdetection-msr99/uav-detection-blxxz)
- **Split**: 6877 train / 1966 val / 985 test (≈70/20/10)
- **Preprocessing**: Auto-orient → Resize to 640×640
- **Augmentations**: None beyond Ultralytics defaults

---

## Development Workflows

### Install Dependencies
```bash
pip install -r requirements.txt
# Also needed for ONNX inference:
pip install onnxruntime
```

### Run Video Inference
```bash
python video_inference.py
# Input:  anduril_swarm.mp4
# Output: anduril_swarm_detections.mp4
```

### Retrain the Model
1. Update dataset path in `train.py`
2. Run:
```bash
python train.py
```
Training artifacts saved to `runs/detect/train<N>/`.

### Run Validation
1. Update model and dataset paths in `validation.py`
2. Run:
```bash
python validation.py
```

### Export to ONNX (from PyTorch checkpoint)
```python
from ultralytics import YOLO
model = YOLO("yolov11n-UAV-finetune.pt")
model.export(format="onnx")
```

---

## Model Output Format

The ONNX model outputs shape `[1, 7, 8400]`:
- Axis 1: 4 box coords (x_center, y_center, width, height) + 3 class scores
- Axis 2: 8400 candidate detections (anchors)
- Transposed in postprocessing to `[8400, 7]`

Bounding boxes are in normalized model-space coordinates and must be scaled back to the original frame using the stored `scale` and `(dx, dy)` padding offsets.

---

## Conventions and Gotchas

1. **Paths are container-absolute** in `train.py` and `validation.py` (`/workspace/...`). Always update before running in a new environment.

2. **ONNX inference is CPU-only** by default (`CPUExecutionProvider`). For GPU inference, switch to `CUDAExecutionProvider` in `video_inference.py:152`.

3. **Class label inconsistency**: `config.json` holds legacy COCO labels; fine-tuned class names are hardcoded in `video_inference.py`. Do not rely on `config.json` for inference class labels.

4. **`uav` vs `UAV`**: These are two separate class IDs (1 and 2) due to dataset labeling. Consider merging for downstream use if distinction is not needed.

5. **Confidence threshold**: Set to `0.2` in `video_inference.py:195`. Adjust based on your precision/recall requirements.

6. **`runs/` directory**: Contains training artifacts including TensorBoard event files. These are large binary files — consider adding `runs/` to `.gitignore` for new checkpoints.

7. **`.DS_Store` files**: Present from macOS development. These should be gitignored.
