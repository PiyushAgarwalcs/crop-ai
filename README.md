# 🌿 Crop Disease AI — Leaf Disease Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

**An end-to-end deep learning system that detects crop leaf diseases in real time using EfficientNet and ONNX Runtime — deployed on Hugging Face Spaces.**

[🚀 Live Demo](https://huggingface.co/spaces/PiyushAgX/crop-ai) · [📊 Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) · [👤 Author](#-author)

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Project Structure](#-project-structure)
- [Training Pipeline](#-training-pipeline)
- [Inference & Deployment](#-inference--deployment)
- [Disease Classes & Remedies](#-disease-classes--remedies)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 🔍 Overview

Crop diseases are a leading cause of agricultural yield loss worldwide. Early and accurate identification is critical for timely intervention. This project automates leaf disease detection using **transfer learning on EfficientNet-B0**, enabling farmers and agronomists to:

- Upload a leaf image and get an **instant disease prediction**
- Receive a **confidence score** for the diagnosis
- Get **actionable remedies and prevention tips** for each detected disease

The model is trained on the **PlantVillage dataset** (15 classes, ~20,000+ images) and served as a **CPU-optimized ONNX model** through a clean Gradio web interface hosted on **Hugging Face Spaces**.

---

## 🚀 Live Demo

> **Try it instantly — no setup required.**

🔗 **[https://huggingface.co/spaces/PiyushAgX/crop-ai](https://huggingface.co/spaces/PiyushAgX/crop-ai)**

Upload any leaf image of Bell Pepper, Potato, or Tomato and receive:
- 🦠 Predicted disease class
- 📊 Confidence percentage
- 🌱 Recommended actions and prevention strategy

---

## 📊 Dataset

**Source:** [PlantVillage Leaf Disease Dataset — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

| Property | Details |
|---|---|
| Total Images | ~20,000+ |
| Image Resolution | 256 × 256 px |
| Number of Classes | 15 |
| Crops Covered | Tomato, Potato, Bell Pepper |
| Split Used | Train / Validation |

### 🌾 Disease Classes

| # | Crop | Class |
|---|---|---|
| 1 | 🫑 Bell Pepper | Bacterial Spot |
| 2 | 🫑 Bell Pepper | Healthy |
| 3 | 🥔 Potato | Early Blight |
| 4 | 🥔 Potato | Late Blight |
| 5 | 🥔 Potato | Healthy |
| 6 | 🍅 Tomato | Bacterial Spot |
| 7 | 🍅 Tomato | Early Blight |
| 8 | 🍅 Tomato | Late Blight |
| 9 | 🍅 Tomato | Leaf Mold |
| 10 | 🍅 Tomato | Septoria Leaf Spot |
| 11 | 🍅 Tomato | Spider Mites (Two-spotted) |
| 12 | 🍅 Tomato | Target Spot |
| 13 | 🍅 Tomato | Yellow Leaf Curl Virus |
| 14 | 🍅 Tomato | Mosaic Virus |
| 15 | 🍅 Tomato | Healthy |

### 🔄 Data Augmentation

To improve generalization and combat overfitting, the following augmentations were applied during training:

- Random horizontal & vertical flipping
- Random rotation
- Zoom and scale variation
- Brightness and contrast adjustment
- ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

---

## 🧠 Model Architecture

### Why EfficientNet-B0?

| Feature | EfficientNet-B0 | VGG16 | ResNet50 |
|---|---|---|---|
| Parameters | ~5.3M | ~138M | ~25M |
| Top-1 Accuracy (ImageNet) | 77.1% | 71.3% | 76.0% |
| Inference on CPU | ✅ Fast | ⚠️ Slow | ✅ Moderate |
| Compound Scaling | ✅ Yes | ❌ No | ❌ No |

EfficientNet uses **compound scaling** — uniformly scaling depth, width, and resolution — achieving superior accuracy with significantly fewer parameters, making it ideal for **CPU-only deployment environments**.

### Transfer Learning Strategy

```
EfficientNet-B0 (pretrained on ImageNet)
    │
    ├── Backbone: Frozen (feature extractor)
    │
    └── Classifier Head: Fine-tuned
            └── Linear(1280 → 15 classes)
```

- **Backbone frozen** → preserves rich ImageNet features
- **Only classifier trained** → prevents overfitting, faster convergence
- **Input resolution:** 224 × 224 px
- **Output:** 15-class softmax probabilities

---

## 📁 Project Structure

```
crop_disease_ai/
│
├── 📁 src/                          # Core ML source code
│   ├── config.py                    # Training hyperparameters & paths
│   ├── 📁 data/
│   │   ├── dataset.py               # Custom PyTorch Dataset & DataLoaders
│   │   ├── generate_labels.py       # Label file generator
│   │   ├── split_dataset.py         # Train/val dataset splitter
│   │   └── transforms.py            # Augmentation pipelines
│   ├── 📁 models/
│   │   ├── model.py                 # EfficientNet-B0 model builder
│   │   └── load_model.py            # Checkpoint loader utility
│   ├── 📁 training/
│   │   ├── train.py                 # Full training loop
│   │   ├── evaluate.py              # Evaluation metrics
│   │   └── utils.py                 # Training utilities
│   └── 📁 inference/
│       ├── predict.py               # PyTorch inference pipeline
│       └── preprocess.py            # Image preprocessing
│
├── 📁 deployment/
│   └── 📁 gradio_app/
│       ├── app.py                   # Gradio web interface
│       ├── inference.py             # ONNX Runtime inference engine
│       ├── labels.json              # Class index → label mapping
│       └── remedies.json            # Disease → remedy & prevention info
│
├── 📁 data/
│   ├── raw/                         # Original dataset (PlantVillage)
│   └── processed/                   # Train/val split after preprocessing
│
├── 📁 experiments/                  # Experiment logs & checkpoints
├── model.pth                        # Trained PyTorch model weights
├── requirements.txt                 # Python dependencies
└── .gitignore
```

---

## 🏋️ Training Pipeline

### Configuration (`src/config.py`)

| Parameter | Value |
|---|---|
| Model | `efficientnet_b0` |
| Image Size | `224 × 224` |
| Batch Size | `32` |
| Epochs | `10` |
| Optimizer | Adam |
| Learning Rate | `1e-3` |
| Loss Function | Weighted Cross-Entropy |

### Class Imbalance Handling

The dataset has unequal class distributions. To ensure fair learning across all 15 classes, **inverse-frequency class weights** are computed at runtime and passed to the loss function:

```python
class_weights = [1.0 / count_per_class]
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

### Training

```bash
python -m src.training.train
```

The training script:
1. Detects GPU (CUDA) and falls back to CPU if unavailable
2. Loads train/val splits from `data/processed/`
3. Trains only the classifier head (frozen backbone)
4. Saves model weights to `model.pth` upon completion

---

## ⚡ Inference & Deployment

### ONNX Export

The trained PyTorch model is exported to **ONNX format** for faster, framework-agnostic inference:

- Runtime: `onnxruntime` (CPU provider)
- No GPU dependency — runs anywhere
- Significantly reduced inference latency vs. PyTorch on CPU

### Inference Pipeline

```
Input Image
    │
    ▼
Resize → 224×224
    │
    ▼
Normalize (ImageNet stats)
    │
    ▼
ONNX Runtime Session
    │
    ▼
Softmax → Top Class + Confidence
    │
    ▼
Remedy Lookup (remedies.json)
    │
    ▼
Output: Disease | Confidence | Remedy
```

### Gradio Web App

The app (`deployment/gradio_app/app.py`) provides a clean drag-and-drop interface:

```bash
cd deployment/gradio_app
python app.py
```

### Hugging Face Deployment

The production app is hosted on **Hugging Face Spaces** (CPU tier):

- 🔗 [https://huggingface.co/spaces/PiyushAgX/crop-ai](https://huggingface.co/spaces/PiyushAgX/crop-ai)
- Zero infrastructure management
- Always-on, publicly accessible
- Free CPU-based hosting

---

## 🩺 Disease Classes & Remedies

The system provides structured remedies for every class, stored in `remedies.json`:

| Class | Cause | Key Remedy |
|---|---|---|
| Pepper — Bacterial Spot | *Xanthomonas* bacteria | Copper-based bactericides, crop rotation |
| Potato — Early Blight | *Alternaria solani* fungus | Mancozeb fungicide, remove infected leaves |
| Potato — Late Blight | *Phytophthora infestans* | Metalaxyl, destroy infected plants immediately |
| Tomato — Bacterial Spot | *Xanthomonas* bacteria | Copper sprays, disease-free seeds |
| Tomato — Early Blight | *Alternaria solani* | Fungicide application, mulching |
| Tomato — Late Blight | *Phytophthora infestans* | Systemic fungicides, resistant varieties |
| Tomato — Leaf Mold | *Passalora fulva* | Reduce humidity, improve ventilation |
| Tomato — Septoria Leaf Spot | *Septoria lycopersici* | Remove infected leaves, avoid splash watering |
| Tomato — Spider Mites | Two-spotted spider mite | Neem oil/miticides, increase humidity |
| Tomato — Target Spot | *Corynespora cassiicola* | Fungicides, proper plant spacing |
| Tomato — Yellow Leaf Curl Virus | Whitefly-transmitted virus | Control whiteflies, insect-proof nets |
| Tomato — Mosaic Virus | Contact-transmitted virus | Remove plants, disinfect tools |
| Healthy (all crops) | — | Routine monitoring, balanced fertilization |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | PyTorch, TorchVision |
| **Model** | EfficientNet-B0 (pretrained) |
| **Inference Runtime** | ONNX, ONNXRuntime |
| **Web Framework** | Gradio |
| **Image Processing** | Pillow, OpenCV, NumPy |
| **Data Science** | scikit-learn, matplotlib |
| **Deployment** | Hugging Face Spaces (CPU) |
| **Dataset** | PlantVillage (Kaggle) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/PiyushAgX/crop-disease-ai.git
cd crop-disease-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the [PlantVillage dataset from Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) and place the raw images inside `data/raw/`. Then run:

```bash
python -m src.data.split_dataset
```

### 5. Train the Model

```bash
python -m src.training.train
```

The model weights will be saved to `model.pth`.

### 6. Export to ONNX

```bash
python -m src.inference.export   # (if export script is available)
```

### 7. Run the Gradio App Locally

```bash
cd deployment/gradio_app
python app.py
```

Open your browser at `http://localhost:7860`.

---

## 📦 Requirements

```
torch
torchvision
numpy<2.0
opencv-python
pillow
scikit-learn
tqdm
matplotlib
onnx
onnxruntime
gradio
```

---

## 👤 Author

**Piyush Agarwal**
Aspiring Software & Machine Learning Engineer

- 🔗 **Live App:** [huggingface.co/spaces/PiyushAgX/crop-ai](https://huggingface.co/spaces/PiyushAgX/crop-ai)
- 🤗 **Hugging Face:** [huggingface.co/PiyushAgX](https://huggingface.co/PiyushAgX)

---

<div align="center">

Made with ❤️ to empower farmers with AI

⭐ **Star this repo if you found it helpful!**

</div>
