# Data Distribution & Preprocessing Documentation

## Overview

This document describes:

- Image preprocessing pipeline  
- Noise injection strategy  
- NON-IID federated data splitting  
- Dataset loading process  
- Federated client representation  

This setup is designed specifically for **Federated Learning experiments** with:

- Non-IID distribution  
- Class imbalance  
- Disjoint client datasets (no overlap)  

---

# 1️⃣ Image Preprocessing

## Gaussian Noise Injection

To simulate real-world medical variability and improve robustness, Gaussian noise is added to images.

```python
def add_gaussian_noise(img, std=0.05):
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    img = img.astype(np.float32)
    img = img / 255.0
    img += noise
    return np.clip(img, 0.0, 1.0)
```

### What It Does

- Converts image to float32
- Normalizes pixel values to [0, 1]
- Adds Gaussian noise with standard deviation = 0.05
- Clips values to valid range [0, 1]

This simulates real-world imaging noise.

---

## Batch Preprocessing

```python
def preprocess_images(images):
    processed = np.empty(
        (len(images), 224, 224, 3),
        dtype=np.float32
    )
    for i in range(len(images)):
        processed[i] = add_gaussian_noise(images[i])
    return processed
```

### Purpose

- Applies noise augmentation to all images
- Ensures consistent shape: (224, 224, 3)
- Outputs float32 tensor ready for training

---

# 2️⃣ NON-IID Disjoint Data Split

## Federated Split Strategy

```python
def non_iid_split_disjoint(images, labels, num_clients=3):
```

### Properties

- NON-IID
- Class Imbalanced
- Disjoint (no shared images)
- 3 Clients

---

## Class Definitions

| Label | Class Name |
|-------|------------|
| 0     | Benign     |
| 1     | Malignant  |

---

## Client Distribution Ratios

| Client | Benign | Malignant | Distribution Type |
|---------|---------|------------|-------------------|
| Client 1 | 80% | 20% | Mostly Benign |
| Client 2 | 20% | 80% | Mostly Malignant |
| Client 3 | 50% | 50% | Balanced |

```python
ratios = [
    (0.8, 0.2),
    (0.2, 0.8),
    (0.5, 0.5)
]
```

---

## How Splitting Works

1. Separate indices of each class
2. Shuffle independently
3. Allocate class samples based on predefined ratios
4. Ensure no overlap between clients
5. Return list of client datasets

This mimics real-world hospital distribution differences.

---

# 3️⃣ Dataset Loading

```python
def load_data(
    base_dir="images",
    img_size=224,
    max_images_per_class=3000
):
```

## Directory Structure Expected

```
images/
    benign/
    malignant/
```

---

## Loading Logic

- Walk through each class directory
- Read images using OpenCV
- Resize to 224×224
- Limit number per class
- Store images and labels

```python
class_map = {
    "benign": 0,
    "malignant": 1
}
```

---

## Output

Returns:

```python
images: np.array
labels: np.array
```

Shape:

- Images → (N, 224, 224, 3)
- Labels → (N,)

---

# 4️⃣ Federated Client Object

```python
class FederatedClient:
    def __init__(self, client_id, images, labels):
        self.client_id = client_id
        self.images = images
        self.labels = labels
```

## Summary Function

```python
def summary(self):
    unique, counts = np.unique(self.labels, return_counts=True)
    return dict(zip(unique, counts))
```

### Purpose

- Displays class distribution per client
- Useful for debugging NON-IID splits

Example output:

```python
{0: 640, 1: 160}
```

---

# 🎯 Why This Setup is Important for Federated Learning

- Simulates real-world hospital imbalance
- Tests model robustness under skewed data
- Prevents data leakage across clients
- Introduces realistic noise
- Enables proper evaluation of aggregation strategies

---

# ✅ Final Pipeline Flow

1. Load raw images  
2. Resize to 224×224  
3. Add Gaussian noise  
4. Split into NON-IID disjoint clients  
5. Train in federated setting  

---

This data pipeline is specifically designed to stress-test federated aggregation under realistic medical imaging conditions.