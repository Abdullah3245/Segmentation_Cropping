# Segmentation-Driven Cropping Pipeline  
### (SAM → Masks → Bounding Boxes → COCO → Crops)

---

## Overview

This project implements a segmentation-first cropping workflow using the **Segment Anything Model (SAM)**.

## Pipeline Stages

### 1. Image Input

Raw images are provided to SAM.

### 2. Segmentation via SAM

SAM predicts segmentation masks:

### 3. Mask → Bounding Box Conversion

Bounding boxes are computed from mask geometry

### 4. COCO JSON Generation

Bounding boxes are stored using COCO detection format

### 5. Cropping

Bounding boxes enable deterministic cropping
