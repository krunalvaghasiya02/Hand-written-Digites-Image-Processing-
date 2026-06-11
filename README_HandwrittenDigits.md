# ✍️ Handwritten Digit Recognition
### Deep Learning | CNN | MNIST | TensorFlow/Keras

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-CNN-red)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.9%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Problem Statement

Handwritten digit recognition is a foundational Computer Vision problem with real-world applications in postal automation, bank cheque processing, and digitizing handwritten forms. This project builds a **Convolutional Neural Network (CNN)** that reads handwritten digits (0–9) from images with **98.9% accuracy** — matching near-human performance.

---

## 📊 Dataset Overview

| Property | Details |
|---|---|
| **Dataset** | MNIST (Modified National Institute of Standards and Technology) |
| **Training Images** | 60,000 |
| **Test Images** | 10,000 |
| **Image Size** | 28×28 pixels, grayscale |
| **Classes** | 10 (digits 0–9) |
| **Pixel Range** | 0–255 → normalized to 0–1 |

> MNIST is the benchmark dataset for image classification — used by researchers worldwide.

---

## 🔧 Project Workflow

```
Load MNIST → Normalize → Reshape → Build CNN → Train → Evaluate → 
Confusion Matrix → Test on Real Handwritten Images
```

### Step 1 — Data Preprocessing
```python
# Normalize pixel values
X_train = X_train / 255.0
X_test  = X_test  / 255.0

# Reshape for CNN input: (samples, height, width, channels)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test  = X_test.reshape(-1, 28, 28, 1)
```

### Step 2 — CNN Architecture

```
Input (28×28×1)
    ↓
Conv2D (32 filters, 3×3, ReLU)   ← Detects edges, curves
    ↓
MaxPooling2D (2×2)
    ↓
Conv2D (64 filters, 3×3, ReLU)   ← Detects complex patterns
    ↓
MaxPooling2D (2×2)
    ↓
Flatten
    ↓
Dense (64 neurons, ReLU)
    ↓
Dropout (0.5)                     ← Prevents overfitting
    ↓
Dense (10 neurons, Softmax)       ← Output: probability per digit
```

### Step 3 — Training Configuration

| Parameter | Value |
|---|---|
| **Optimizer** | Adam (adaptive learning rate) |
| **Loss Function** | Sparse Categorical Crossentropy |
| **Epochs** | 5 |
| **Batch Size** | 32 |
| **Validation Split** | 20% of training data |

### Step 4 — Why CNN? (Not simple ML)

| Approach | How it sees images | Performance |
|---|---|---|
| Logistic Regression | Flat array of pixels | ~92% |
| Random Forest | Flat array of pixels | ~94% |
| **CNN** ✅ | **Spatial patterns (edges, curves, shapes)** | **~99%** |

CNNs understand **where** things are in an image — that's the key advantage.

---

## 📈 Results

| Metric | Value |
|---|---|
| **Training Accuracy** | ~99.2% |
| **Test Accuracy** | **98.9%** |
| **Training Loss** | ~0.025 |
| **Test Loss** | ~0.045 |

> Minimal gap between training and test accuracy → **No overfitting** ✅

### Confusion Matrix Analysis

- **Diagonal is near-perfect** — most digits classified correctly
- Minor confusion between visually similar digits:
  - `9` ↔ `4` (similar top curve)
  - `9` ↔ `8` (similar overall shape)
  - `2` ↔ `8` (similar bottom curve)
- This mirrors what **humans find hard too**!

### Tested on Real Handwritten Images
- Loaded actual handwritten digit images (`digit0.jpeg` to `digit9.jpeg`)
- Model correctly predicted all custom real-world test images ✅

---

## 💡 Key Learnings

1. **Normalization is critical** — dividing by 255 speeds up training significantly
2. **Max Pooling** reduces spatial dimensions while preserving important features
3. **Dropout** prevents overfitting by randomly deactivating neurons during training
4. **Softmax output** gives probability distribution — not just a class label
5. Only 5 epochs needed — MNIST is a "clean" dataset, models learn fast

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep Learning | TensorFlow 2.x, Keras |
| Data | NumPy, pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-learn (confusion matrix, classification report) |
| Image Processing | PIL (Pillow) |

---

## 📁 Project Structure

```
handwritten-digit-recognition/
│
├── notebooks/
│   └── HandWrittenDigits.ipynb   # Main notebook
│
├── test_images/
│   ├── digit0.jpeg               # Real handwritten 0
│   ├── digit1.jpeg               # Real handwritten 1
│   └── ...                       # digits 0–9
│
├── images/
│   ├── sample_digits.png         # Grid of MNIST samples
│   ├── training_accuracy.png     # Train vs Val accuracy curve
│   ├── training_loss.png         # Train vs Val loss curve
│   ├── confusion_matrix.png      # 10×10 confusion matrix heatmap
│   └── real_predictions.png     # Real handwritten digit predictions
│
└── README.md
```

---

## 📸 Graphs to Add in This README

> **Save from your notebook and upload to `images/` folder:**

1. **`confusion_matrix.png`** — 10×10 heatmap (most impressive — near-perfect diagonal) ⭐ MUST HAVE
2. **`training_accuracy.png`** — Train vs Validation accuracy over epochs (shows no overfitting)
3. **`real_predictions.png`** — Grid of your own handwritten digit predictions ⭐ MOST UNIQUE

**To embed in README:**
```markdown
## Sample MNIST Digits
![Samples](images/sample_digits.png)

## Training History
![Training Accuracy](images/training_accuracy.png)

## Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## Real Handwritten Digit Predictions
![Real Predictions](images/real_predictions.png)
```

---

## 👤 Author

**Krunal Vaghasiya**
- LinkedIn: [linkedin.com/in/krunal02](https://www.linkedin.com/in/krunal02)
- GitHub: [github.com/krunalvaghasiya02](https://github.com/krunalvaghasiya02)
