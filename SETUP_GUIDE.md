# 🚀 Complete Setup Guide for School LPR YOLOv10n

## Prerequisites

- Windows/Mac/Linux
- Python 3.8+
- NVIDIA GPU (optional but recommended)
- 8GB+ RAM
- 50GB+ free storage

---

## Step 1: Clone Repository

```bash
git clone https://github.com/nhatphidoce/school-lpr-yolov10n.git
cd school-lpr-yolov10n
```

---

## Step 2: Setup Python Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**If you have GPU (CUDA 11.8):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Step 4: Prepare Dataset

### Option A: Using LabelImg GUI

```bash
labelimg
```

**Steps:**
1. Click `Open Dir` → Select `data/raw/images/`
2. Click `Change Save Dir` → Select `data/raw/annotations/`
3. Create class: `vehicle`
4. Create class: `license_plate`
5. For each image:
   - Draw box around vehicle → label as `vehicle`
   - Draw box around plate → label as `license_plate`
   - Press `Ctrl+S` to save (XML format)

### Option B: Automatic Build

```bash
python src/dataset_builder.py \
    --raw-images data/raw/images \
    --raw-labels data/raw/annotations \
    --output-dir data \
    --augment \
    --augment-ratio 3
```

---

## Step 5: Train Model

```bash
python src/train.py \
    --model yolov10n \
    --data configs/data.yaml \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640
```

**Monitor training:**
- Tensorboard: `tensorboard --logdir runs/detect/school_lpr_v1`
- Check metrics in `runs/detect/school_lpr_v1/results.csv`

---

## Step 6: Validate & Test

```bash
# Validate
python src/train.py \
    --mode validate \
    --weights runs/detect/school_lpr_v1/weights/best.pt \
    --data configs/data.yaml

# Test on images
python src/inference.py \
    --model runs/detect/school_lpr_v1/weights/best.pt \
    --source data/images/test/ \
    --conf 0.5 \
    --ocr
```

---

## Step 7: Run Inference

### Single Image
```bash
python src/inference.py \
    --model models/best.pt \
    --source test.jpg \
    --conf 0.5 \
    --ocr
```

### Video
```bash
python src/inference.py \
    --model models/best.pt \
    --source school_gate.mp4 \
    --conf 0.5 \
    --ocr \
    --output detected.mp4
```

### Webcam (Real-time)
```bash
python src/inference.py \
    --model models/best.pt \
    --source webcam \
    --conf 0.5 \
    --ocr
```

---

## Step 8: Start API Server

```bash
python src/server.py
```

**Access:**
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/

**Test API:**
```bash
# Detect in image
curl -X POST http://localhost:8000/detect/image \
  -F "file=@test.jpg" \
  -F "conf=0.5"

# Get vehicle log
curl http://localhost:8000/vehicles

# Get statistics
curl http://localhost:8000/statistics
```

---

## Troubleshooting

### CUDA Not Detected
```bash
# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory
```bash
# Reduce batch size
python src/train.py --batch-size 8  # Instead of 16

# Or reduce image size
python src/train.py --img-size 416  # Instead of 640
```

### LabelImg Issues
```bash
# Reinstall
pip uninstall labelimg -y
pip install labelimg
```

### PaddleOCR Download Failed
```bash
# PaddleOCR will auto-download models on first run
# If blocked, manually download from Baidu Drive and place in:
# ~/.paddleocr/
```

---

## Directory Structure After Setup

```
school-lpr-yolov10n/
├── venv/                          # Virtual environment
├── data/
│   ├── raw/
│   │   ├── images/               # Raw images
│   │   └── annotations/          # XML annotations from LabelImg
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── annotations/
│   │   ├── train/                # YOLO format
│   │   ├── val/
│   │   └── test/
│   └── data.yaml                 # YOLO config
├── runs/
│   └── detect/
│       └── school_lpr_v1/        # Training results
│           ├── weights/
│           │   ├── best.pt
│           │   └── last.pt
│           ├── results.csv
│           └── plots/
├── src/
│   ├── dataset_builder.py
│   ├── train.py
│   ├── inference.py
│   └── server.py
└── models/
    └── best.pt                   # Copy of best weights
```

---

## Expected Timeline

| Task | Time |
|------|------|
| Setup & Installation | 15 min |
| Dataset Annotation | 2-4 hours |
| Dataset Building | 10 min |
| Model Training | 2-4 hours (GPU) |
| Validation & Testing | 30 min |
| API Deployment | 10 min |
| **Total** | **5-9 hours** |

---

## Next Steps

1. ✅ Follow SETUP_GUIDE.md (this file)
2. 📊 See README.md for detailed documentation
3. 📝 Update `thesis/report.md` with your results
4. 🚀 Deploy to production server

---

**Happy Training! 🚀**
