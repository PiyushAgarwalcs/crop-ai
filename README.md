# 🌾 Crop Disease Detection System

An end-to-end deep learning–based web application that detects crop diseases from leaf images using an EfficientNet model.  
The system enables farmers and researchers to upload plant leaf images and receive accurate disease predictions in real time.

---

## 🚀 Project Overview

Crop diseases significantly reduce agricultural productivity. This project aims to automate disease identification using computer vision and deep learning, minimizing manual inspection and enabling faster intervention.

The application is trained on a large, labeled dataset of crop leaf images and deployed as a web app for easy accessibility.

---

## 🧠 Why EfficientNet?

EfficientNet was chosen over traditional CNN architectures (VGG, ResNet, Inception) due to the following reasons:

- Uses **compound scaling** to balance network depth, width, and resolution
- Achieves **higher accuracy with fewer parameters**
- Faster inference and lower memory usage
- Well-suited for **deployment on CPU-only environments**

This makes EfficientNet ideal for real-world, production-level applications.

---

## 📊 Dataset Details

- Publicly available **plant leaf disease dataset**
- Contains **thousands of labeled images** across multiple crop disease classes
- Images captured under varying lighting and background conditions

### Data Augmentation Techniques
To improve generalization and reduce overfitting:
- Random rotation
- Horizontal & vertical flipping
- Zoom and scale variation
- Brightness and contrast adjustment

---

## 🏗️ Model Training

- Framework: **PyTorch**
- Training Strategy: **Transfer Learning**
- Loss Function: Cross-Entropy Loss
- Optimizer: Adam
- Evaluation Metrics: Accuracy

The pretrained EfficientNet backbone accelerates training while maintaining strong generalization performance.

---

## 🌐 Web Application

- Built using **Gradio**
- Allows users to upload images and receive instant predictions
- Clean and responsive user interface
- Designed for real-time inference

---

## ☁️ Deployment

- Deployed on **Hugging Face Spaces**
- Runs on CPU without GPU dependency
- Optimized for size and inference speed
- Fully reproducible and production-ready

---

## 🛠️ Tech Stack

- **Python**
- **PyTorch**
- **EfficientNet**
- **Gradio**
- **Hugging Face Spaces**
---

## 👤 Author

**Piyush Agarwal**  
Aspiring Software & Machine Learning Engineer

🔗 Live Demo: https://huggingface.co/spaces/PiyushAgX/crop-ai
