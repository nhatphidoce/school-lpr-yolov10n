# 🚗 School License Plate Recognition System
## Using YOLOv10n - Graduation Thesis Project

**Complete pipeline for detecting and recognizing vehicle license plates at school entrances/exits using YOLOv10n**

## 📋 Project Features

- **Object Detection**: YOLOv10n for fast vehicle & license plate detection
- **OCR Integration**: PaddleOCR for Vietnamese license plate text recognition
- **Dataset Tools**: Complete annotation and augmentation pipeline
- **Real-time Inference**: FastAPI server for live processing
- **School-specific**: Handles peak hours, queuing vehicles, multiple entrances
- **Complete Documentation**: Ready for graduation thesis

## 🎯 Project Objectives

1. ✅ Build comprehensive dataset from school camera footage
2. ✅ Implement YOLOv10n object detection model
3. ✅ Integrate OCR for plate recognition
4. ✅ Deploy real-time inference system
5. ✅ Create REST API for school system integration
6. ✅ Generate detailed thesis documentation

## 📁 Project Structure

```
school-lpr-yolov10n/
├── 📊 data/
│   ├── raw/                          # Raw videos from school cameras
│   ├── images/
│   │   ├── train/                    # Training images
│   │   ├── val/                      # Validation images
│   │   └── test/                     # Test images
│   └── annotations/
│       ├── train/                    # YOLO format labels
│       ├── val/
│       └── test/
│
├── 🐍 src/
│   ├── __init__.py
│   ├── dataset_builder.py            # Dataset preparation & augmentation
│   ├── train.py                      # YOLOv10n training script
│   ├── inference.py                  # Real-time inference
│   ├── server.py                     # FastAPI server
│   └── utils.py                      # Helper functions
│
├── ⚙️ configs/
│   ├── data.yaml                     # YOLO dataset config
│   └── training_config.yaml          # Training parameters
│
├── 📈 runs/
│   ├── detect/                       # Training results
│   ├── videos/                       # Inference video outputs
│   └── test/                         # Test results
│
├── 📓 notebooks/
│   └── exploration.ipynb             # EDA & visualization
│
├── 📄 thesis/
│   ├── report.md                     # Thesis report template
│   ├── methodology.md                # Technical methodology
│   ├── results.md                    # Results & evaluation
│   └── figures/                      # Charts & visualizations
│
├── 🛠️ models/
│   └── best.pt                       # Trained model weights
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Quick Start Guide

### 1. Installation

```bash
# Clone repository
git clone https://github.com/nhatphidoce/school-lpr-yolov10n.git
cd school-lpr-yolov10n

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

#### Option A: Manual Annotation with LabelImg

```bash
# Install LabelImg (if not in requirements)
pip install labelimg

# Run LabelImg
labelimg

# Steps:
# 1. Open Dir → data/raw/images/
# 2. Create class: "vehicle", "license_plate"
# 3. Draw bounding boxes
# 4. Save annotations (XML format)
```

#### Option B: Automatic Dataset Building

```bash
# Place raw images in data/raw/images/
# Place XML annotations in data/raw/annotations/

# Convert and build dataset
python src/dataset_builder.py \
    --raw-images data/raw/images \
    --raw-labels data/raw/annotations \
    --output-dir data \
    --augment \
    --augment-ratio 2
```

### 3. Training YOLOv10n

```bash
# Train model
python src/train.py \
    --model yolov10n \
    --data configs/data.yaml \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640
```

**Training Parameters:**
- Model: YOLOv10n (nano - fastest)
- Epochs: 100
- Batch Size: 16
- Image Size: 640x640
- Device: GPU (auto-detect CUDA)

**Expected Results:**
- Training Time: ~2-4 hours (GPU)
- mAP50: >85%
- Inference Speed: 25-40ms per frame

### 4. Validation & Testing

```bash
# Validate on val set
python src/train.py \
    --mode validate \
    --weights runs/detect/school_lpr_v1/weights/best.pt \
    --data configs/data.yaml

# Test on test images
python src/train.py \
    --mode test \
    --weights runs/detect/school_lpr_v1/weights/best.pt \
    --source data/images/test/
```

### 5. Inference

#### Single Image

```bash
python src/inference.py \
    --model models/best.pt \
    --source test_image.jpg \
    --conf 0.5 \
    --ocr
```

#### Video File

```bash
python src/inference.py \
    --model models/best.pt \
    --source school_gate.mp4 \
    --conf 0.5 \
    --ocr \
    --output output_detected.mp4
```

#### Webcam (Real-time)

```bash
python src/inference.py \
    --model models/best.pt \
    --source webcam \
    --conf 0.5 \
    --ocr
```

### 6. Start API Server

```bash
# Start FastAPI server
python src/server.py

# API Documentation: http://localhost:8000/docs
# Swagger UI: http://localhost:8000/redoc
```

**API Endpoints:**
- `POST /detect/image` - Detect plates in image
- `GET /vehicles` - Get vehicle log
- `GET /statistics` - Get detection statistics
- `POST /clear-log` - Clear vehicle log

## 📊 Expected Performance

| Metric | Target | Actual |
|--------|--------|--------|
| **mAP50** | >85% | TBD |
| **mAP50-95** | >75% | TBD |
| **Precision** | >88% | TBD |
| **Recall** | >82% | TBD |
| **Inference Speed** | <40ms | TBD |
| **Plate Recognition Accuracy** | >90% | TBD |

## 🛠️ Technologies Used

- **Detection**: YOLOv10n (Ultralytics)
- **OCR**: PaddleOCR
- **Framework**: PyTorch
- **Annotation**: LabelImg
- **API**: FastAPI + Uvicorn
- **Augmentation**: Albumentations
- **Data Format**: YOLO format (txt labels)

## 📈 Training Workflow

```
┌─────────────────────────────────────────────────────┐
│ 1. DATA COLLECTION (School Camera Footage)          │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ 2. ANNOTATION (LabelImg - Draw Bounding Boxes)      │
│    - Vehicle boxes                                  │
│    - License plate boxes                            │
│    - Save as XML                                    │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ 3. DATASET BUILDING                                 │
│    - Convert XML → YOLO format                      │
│    - Split train/val/test (70/15/15)                │
│    - Augmentation (2x-3x)                           │
│    - Generate statistics                            │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ 4. TRAINING YOLOv10n                                │
│    - 100 epochs                                     │
│    - Batch size 16                                  │
│    - Early stopping (patience=20)                   │
│    - Save best weights                              │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ 5. VALIDATION & TESTING                             │
│    - Evaluate on val/test sets                      │
│    - Calculate mAP, precision, recall               │
│    - Generate confusion matrix                      │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ 6. INFERENCE & DEPLOYMENT                           │
│    - Real-time detection from webcam/video          │
│    - OCR for plate text recognition                 │
│    - REST API server                                │
│    - School system integration                      │
└─────────────────────────────────────────────────────┘
```

## 🎓 Thesis Documentation

See `thesis/` directory for:
- `report.md` - Complete thesis report template
- `methodology.md` - Technical approach & implementation
- `results.md` - Experimental results & analysis
- `figures/` - Charts, graphs, and visualizations

## 📚 References

1. Ultralytics YOLOv10 - https://github.com/ultralytics/ultralytics
2. YOLOv10: Real-Time End-to-End Object Detection
3. PaddleOCR - https://github.com/PaddlePaddle/PaddleOCR
4. CVPR 2024 - Object Detection Benchmarks

## 🤝 How to Contribute

Feel free to fork and submit pull requests!

## 📝 License

MIT License

## 📧 Contact

For questions or collaboration, feel free to reach out!

---

**Happy Training! 🚀**
