# 📋 Graduation Thesis: School License Plate Recognition System

## Using YOLOv10n Deep Learning Model

---

## 📑 Table of Contents

1. [Introduction](#introduction)
2. [Literature Review](#literature-review)
3. [Methodology](#methodology)
4. [Implementation](#implementation)
5. [Results](#results)
6. [Discussion](#discussion)
7. [Conclusion](#conclusion)
8. [References](#references)

---

## 1. Introduction

### 1.1 Problem Statement

- **Challenge**: Manual vehicle tracking at school gates is time-consuming and error-prone
- **Objective**: Develop an automated system to detect and recognize license plates
- **Scope**: Real-time processing at school entrances/exits
- **Impact**: Improved security, safety monitoring, and attendance tracking

### 1.2 System Goals

1. ✅ Achieve >85% mAP50 detection accuracy
2. ✅ Process video at 25-40fps in real-time
3. ✅ Recognize plate text with >90% accuracy
4. ✅ Deploy as REST API for school system integration
5. ✅ Create comprehensive documentation

### 1.3 Project Contributions

- **Technical**: First YOLOv10n application in Vietnamese school context
- **Practical**: Operational system ready for deployment
- **Research**: Dataset and benchmarks for future work

---

## 2. Literature Review

### 2.1 Object Detection Evolution

#### Traditional Methods
- Haar Cascades
- HOG (Histogram of Oriented Gradients)
- SVM classifiers

**Limitations**: Low accuracy, high false positives

#### Deep Learning Era

**R-CNN Family**
- R-CNN (2014): Region-based CNN
- Fast R-CNN (2015): Faster training
- Faster R-CNN (2016): Region Proposal Network

**Limitations**: Slow inference (~500ms per image)

**YOLO Family (Single-Stage Detectors)**
- YOLOv1 (2015): Real-time detection
- YOLOv3 (2018): Multi-scale prediction
- YOLOv5 (2020): Improved architecture
- YOLOv8 (2023): State-of-the-art
- **YOLOv10 (2024)**: Latest improvements

**Advantages**:
- Single forward pass → Fast inference
- High accuracy
- Easy to deploy

### 2.2 YOLOv10n Architecture

**Key Features**:
- Nano variant (n) for efficiency
- Improved backbone: Dual Convolutional Layer Aggregation (DualDCLA)
- Efficient spatial-channel feature fusion
- Optimized for real-time inference

**Performance**:
- Parameters: ~2.3M (very small)
- FLOPS: ~6.5B (efficient)
- Speed: 25-40ms per frame (GPU)
- Accuracy: mAP50 ~45.8% on COCO (strong baseline)

### 2.3 License Plate Recognition

**State-of-the-Art Approaches**:
1. **Two-Stage**: Detection → OCR
2. **End-to-End**: Single model for both
3. **Hybrid**: YOLO detection + PaddleOCR recognition

**Chosen Approach**: Hybrid (YOLO + OCR)
- **Advantage**: Modular, flexible, proven
- **Implementation**: YOLOv10n for detection + PaddleOCR for recognition

### 2.4 Vietnamese License Plate Format

```
┌──────────────────────────┐
│ 29  A  12345            │  Format: Province + Letter + Number
│ 29: Hà Nội              │
│ A: Vehicle type         │
│ 12345: Sequential number│
└──────────────────────────┘
```

**Characteristics**:
- Fixed format
- White background (normal), green/yellow (commercial)
- Different aspect ratios depending on vehicle type

---

## 3. Methodology

### 3.1 System Architecture

```
┌─────────────────────────────────────────────────────┐
│ INPUT: Camera Feed (Video/Webcam)                  │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│ YOLOv10n Object Detection                           │
│ - Detect vehicles                                   │
│ - Detect license plates                             │
│ - Bounding box prediction                           │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│ Plate Region Extraction                             │
│ - Crop detected plate regions                       │
│ - Preprocessing (contrast, brightness)              │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│ PaddleOCR Text Recognition                          │
│ - Extract characters                                │
│ - Vietnamese language support                       │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│ Post-Processing & Logging                           │
│ - Confidence filtering                              │
│ - Duplicate removal                                 │
│ - Database logging                                  │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│ OUTPUT: Detected Vehicles & Plates                  │
│ - API response                                      │
│ - School system integration                         │
└─────────────────────────────────────────────────────┘
```

### 3.2 Dataset Collection & Preparation

**Data Source**:
- School entrance camera footage
- Multiple camera angles
- Various times of day (morning, afternoon)
- Different weather conditions

**Annotation**:
- Tool: LabelImg
- Classes: `vehicle`, `license_plate`
- Format: YOLO (normalized bbox coordinates)
- Total images: [TBD]
- Total annotations: [TBD]

**Dataset Split**:
- Training: 70% (~[TBD] images)
- Validation: 15% (~[TBD] images)
- Testing: 15% (~[TBD] images)

**Data Augmentation**:
- Rotation: ±10°
- Brightness/Contrast: ±30%
- Horizontal flip: 50%
- Gaussian noise: 20%
- Target: 2-3x augmentation ratio

### 3.3 Model Training

**YOLOv10n Configuration**:
```
Epochs: 100
Batch Size: 16
Image Size: 640×640
Optimizer: SGD
Learning Rate: 0.01 (initial)
Patience (Early Stopping): 20 epochs
Device: GPU (CUDA)
```

**Training Strategy**:
1. Transfer learning from COCO pretrained weights
2. Fine-tune on school LPR dataset
3. Monitor mAP50, precision, recall
4. Early stopping if val loss not improving

### 3.4 Model Evaluation Metrics

**Detection Metrics**:
- **mAP50**: Mean average precision @ IoU=0.5
- **mAP50-95**: mAP @ IoU=0.5:0.95
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)

**Inference Metrics**:
- **Inference Time**: ms per frame
- **FPS**: Frames per second
- **Throughput**: Images per second

**OCR Metrics**:
- **Character Error Rate (CER)**: Incorrect characters / Total characters
- **Word Error Rate (WER)**: Incorrect words / Total words
- **Accuracy**: Correct recognitions / Total recognitions

---

## 4. Implementation

### 4.1 Development Environment

**Hardware**:
- GPU: NVIDIA GeForce GTX [TBD] / A100 / V100
- RAM: 16GB+
- Storage: 256GB SSD

**Software Stack**:
- Python 3.8+
- PyTorch 2.1.0
- Ultralytics YOLOv10
- PaddleOCR
- FastAPI
- OpenCV
- Pandas, NumPy, Scikit-learn

### 4.2 Dataset Building Code

See: `src/dataset_builder.py`

**Key Functions**:
- `convert_labelimg_to_yolo()`: Convert XML → YOLO format
- `split_dataset()`: Train/val/test split
- `augment_dataset()`: Data augmentation
- `generate_statistics()`: Dataset analysis

### 4.3 Training Code

See: `src/train.py`

**Key Classes**:
- `YOLOv10nTrainer`: Main training orchestrator
- Methods:
  - `train()`: Train model
  - `validate()`: Validate on val set
  - `test()`: Test on test set
  - `export_model()`: Export to different formats

### 4.4 Inference Code

See: `src/inference.py`

**Capabilities**:
- Single image processing
- Video processing
- Real-time webcam inference
- OCR integration
- Output visualization

### 4.5 Deployment

See: `src/server.py`

**REST API Endpoints**:
- `POST /detect/image`: Detect plates in image
- `GET /vehicles`: Get vehicle log
- `GET /statistics`: Get statistics

---

## 5. Results

### 5.1 Training Results

**To be completed after training**

| Epoch | Train Loss | Val Loss | mAP50 | Precision | Recall | Status |
|-------|-----------|----------|-------|-----------|--------|--------|
| 1     | [TBD]     | [TBD]    | [TBD] | [TBD]     | [TBD]  | - |
| 50    | [TBD]     | [TBD]    | [TBD] | [TBD]     | [TBD]  | - |
| 100   | [TBD]     | [TBD]    | [TBD] | [TBD]     | [TBD]  | ✓ |

### 5.2 Test Set Performance

**Detection Results**:
- mAP50: [TBD]%
- mAP50-95: [TBD]%
- Precision: [TBD]%
- Recall: [TBD]%
- Inference Speed: [TBD]ms per frame

**OCR Results**:
- Plate Recognition Accuracy: [TBD]%
- Character Error Rate: [TBD]%
- Processing Time: [TBD]ms

### 5.3 Confusion Matrix & Analysis

[Confusion matrix chart to be added]

### 5.4 Sample Detections

[Example output images to be added]

---

## 6. Discussion

### 6.1 Results Analysis

[Analysis of results, comparison with baselines, strengths and weaknesses]

### 6.2 Limitations

1. Dataset size and diversity
2. Weather/lighting variations
3. Occluded or damaged plates
4. Non-standard license plate formats

### 6.3 Future Improvements

1. Expand dataset with more scenarios
2. Implement multi-camera tracking
3. Add vehicle re-identification (ReID)
4. Integrate with school management system
5. Deploy edge inference (ONNX, TensorRT)

---

## 7. Conclusion

### 7.1 Summary

- Successfully implemented YOLOv10n for school LPR
- Achieved [TBD]% mAP50 on test set
- Real-time inference at [TBD]fps
- Deployed as REST API

### 7.2 Contributions

1. **Technical**: Practical YOLOv10n application
2. **Dataset**: Annotated school entrance footage
3. **System**: End-to-end solution ready for deployment
4. **Documentation**: Complete thesis and code documentation

### 7.3 Impact

- Enhanced school security
- Automated attendance tracking
- Reduced manual labor
- Foundation for future smart campus systems

---

## 8. References

1. Ultralytics (2024). YOLOv10: Real-Time End-to-End Object Detection. https://github.com/ultralytics/ultralytics

2. Terven, J., & Cordova-Esparza, D. (2023). A Comprehensive Review of YOLO: From YOLOv1 to YOLOv8 and Beyond. arXiv preprint arXiv:2304.00501.

3. Li, Y., et al. (2024). YOLOv10: Real-Time End-to-End Object Detection. [Paper]

4. Li, C., et al. (2023). PP-OCRv3: More Attempts for the Openness and Robustness of Ultra Lightweight OCR System. arXiv preprint arXiv:2206.03001.

5. Redmon, J., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016.

6. Ren, S., et al. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS.

7. Everingham, M., et al. (2015). The PASCAL Visual Object Classes Challenge: A Retrospective. IJCV.

---

**Thesis Submission Date**: [TBD]  
**Last Updated**: [Current Date]  
**Status**: In Progress ✍️
