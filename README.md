
# Unified Geolocation Project Summary  
### (Angle Regression • Latitude–Longitude Regression • Region-ID Classification)

This project contains **three image-based prediction tasks** — estimating an image’s **orientation angle**, its **geographic coordinates (latitude & longitude)**, and its **region ID**. All tasks use **transfer learning** with ImageNet-pretrained convolutional neural networks and follow a consistent training pipeline involving preprocessing, augmentation, mixed-precision training, and checkpointing.

---

## 🌐 Common Pipeline (Shared Across All Three Tasks)

### **Data Handling**
- Training/validation samples come from `labels_train.csv` and `labels_val.csv`.
- Images are loaded with **PIL** and converted to PyTorch tensors.
- Each custom dataset returns:
  - **Angle Regression:** float angle  
  - **Lat/Lon Regression:** 2D tensor `[lat, lon]`  
  - **Region-ID:** integer class label (0–14)

### **Preprocessing & Augmentation**
- Resize or crop inputs to **224×224**
- Normalize using **ImageNet mean / std**
- Common augmentations:
  - `RandomResizedCrop`
  - `RandomHorizontalFlip`
  - `ColorJitter`
- Classification includes extra augmentations:
  - small rotations (±15°)
  - center crop for validation
  - MixUp & CutMix

### **Transfer Learning Strategy**
- Use ImageNet-trained CNNs as frozen backbones.
- Replace the final head with a task-specific regression/classification layer.
- Train only the head (and optionally the last block) to prevent overfitting on small data.

### **Training Mechanics**
- Mixed-precision training using:
  - `torch.cuda.amp.autocast`
  - `GradScaler`
- Loss functions:
  - Angle / Lat-Lon: **MSE Loss**
  - Region-ID: **Cross-Entropy**
- Optimizers & Schedules:
  - **AdamW** or **SGD** (task-dependent)
  - Cosine Annealing or StepLR schedules
- Best model checkpoint saved based on validation metric.

---

## 🔄 1. Angle Regression (1-D output)

### **Model**
- Backbone: **ResNet-101 (frozen)**
- Head: **1-unit linear layer** to predict angle in degrees.

### **Training**
- Input angles: floats in **0–360°**
- Loss: **MSE**
- Optimizer: AdamW (**lr = 1e-3**, weight decay = 1e-4)
- Scheduler: **Cosine Annealing** (~20 epochs)

### **Evaluation**
- Use **Mean Angular Error (Circular Distance)**  
  `min(|y − ŷ|, 360 − |y − ŷ|)` averaged over dataset.

### **Weights**
**https://drive.google.com/file/d/1JyGnk_9NhXkhNBsZQmWPc9DBOzVaH1oi/view?usp=sharing**

---

## 📍 2. Latitude & Longitude Regression (2-D output)

### **Model**
- Backbone: **ConvNeXt-Tiny (frozen)**
- Head: **2-unit linear layer** → normalized `[lat, lon]`

### **Data Processing**
- Remove extreme coordinate outliers.
- Compute mean/std of lat and lon.
- **Standardize targets** (zero-mean, unit-std) during training.
- **Denormalize** during validation/inference.

### **Training**
- Loss: **2D MSE**
- Optimizer: AdamW (**lr ≈ 1e-4**, weight decay = 1e-4)
- Scheduler: **Cosine Annealing** (20–40 epochs)

### **Evaluation**
- Report MSE on **denormalized** coordinates (original units).

### **Weights**
**https://drive.google.com/file/d/1jUxRNaWxLbuqvwOAnRf0zZzC3Uiz_Che/view?usp=sharing**

---

## 🗺️ 3. Region-ID Classification (15-class output)

### **Model**
- Backbone: **ResNet-50 (frozen)**  
- Head: **15-unit fully-connected classifier**
- Optionally unfreeze final ResNet block.

### **Augmentation**
- Resizing + center crop
- Horizontal flip, small rotations, ColorJitter
- **MixUp & CutMix** using:
  ```python
  mixup_fn = Mixup(
      mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5,
      switch_prob=0.5, mode="batch",
      label_smoothing=0.0, num_classes=15
  )


### **Training**

* Loss: **Cross-Entropy** (with soft labels when mixed)
* Optimizer: **SGD + momentum + weight decay**
* Scheduler: **StepLR** (decay every ~7 epochs)

### **Evaluation**

* Metric: **Validation accuracy**
* Save best checkpoint.

### **Weights**

**[https://drive.google.com/file/d/1LC67B27WmkWV7C7HhZ3wj3u_NjQXYMIS/view?usp=sharing](https://drive.google.com/file/d/1LC67B27WmkWV7C7HhZ3wj3u_NjQXYMIS/view?usp=sharing)**

---

## 📌 Summary

This three-part geolocation system uses:

* **Angle Regression** (ResNet101 → 1 output)
* **Lat-Lon Regression** (ConvNeXt-Tiny → 2 outputs)
* **Region Classification** (ResNet50 → 15 outputs)

All models share a unified training framework:

* ImageNet preprocessing & augmentations
* Frozen backbone + learned task-specific head
* Mixed-precision training
* AdamW/SGD optimizers with learning-rate scheduling
* Best-model checkpointing

Together, these pipelines provide a complete geolocation toolkit capable of predicting **orientation**, **precise coordinates**, and **coarse regional class** from raw images.

