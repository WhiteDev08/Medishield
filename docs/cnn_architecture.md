# Medical CNN Model Documentation

## Overview

This document describes the Convolutional Neural Network (CNN) architecture used for medical image classification.

The model is implemented using **TensorFlow** and **Keras Sequential API**.

- **Input Shape:** `(224, 224, 3)`
- **Number of Classes:** `2`
- **Architecture Type:** Deep CNN with Batch Normalization and Global Average Pooling
- **Output Activation:** Softmax (for multi-class classification)

---

## Model Definition

```python
import tensorflow as tf
from tensorflow.keras import layers, models

def create_medical_cnn(input_shape=(224, 224, 3), num_classes=2):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Block 4
        layers.Conv2D(256, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Classifier
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    return model
```

---

## Architecture Breakdown

### Input Layer
- Accepts images of shape **224 × 224 × 3**
- RGB medical images

---

### Convolution Blocks (Feature Extraction)

Each block contains:
- `Conv2D`
- `BatchNormalization`
- `ReLU`
- `MaxPooling2D`

| Block   | Filters | Kernel Size | Purpose                                  |
|----------|----------|------------|------------------------------------------|
| Block 1  | 32       | 3×3        | Low-level features (edges, textures)     |
| Block 2  | 64       | 3×3        | Intermediate features                    |
| Block 3  | 128      | 3×3        | Higher-level patterns                    |
| Block 4  | 256      | 3×3        | Complex abstract features                |

Pooling reduces spatial dimensions by half after each block.

---

### Global Average Pooling

Replaces traditional Flatten layer.

Advantages:
- Reduces parameters
- Prevents overfitting
- Makes model more stable for federated learning

---

### Fully Connected Classifier

1. `Dense(128, activation="relu")`
2. `Dropout(0.5)` — prevents overfitting
3. `Dense(num_classes, activation="softmax")`

Final output gives class probabilities.

---

## Training Configuration (Typical Usage)

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Metric:** Accuracy

---
## Output

The model returns a compiled Keras Sequential model ready for:

- Centralized training
- Federated Learning (Flower)
- Weight aggregation scenarios