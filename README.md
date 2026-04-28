#  Dog🐕‍🦺 vs Cat🐈 Detection

A deep learning project for binary image classification of dogs and cats, implemented in both **TensorFlow/Keras** and **PyTorch** for comparison and learning purposes.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![PyTorch](https://img.shields.io/badge/PyTorch-1.x-red?logo=pytorch)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![License](https://img.shields.io/badge/License-Educational-purple)

**A dual-framework deep learning journey into pet classification**

[📊 Results](#-performance-comparison) • [📁 Structure](#-project-structure) • [🚀 Quick Start](#-quick-start) • [📘 Notebooks](#-notebooks)

</div>

<details open>
<summary><b>🧠 What's This Project About?</b></summary>
<br>

This repository showcases a complete **binary image classification** pipeline built with **two major deep learning frameworks**:

| Framework | Notebook |
|-----------|----------|
| <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white" height="20"> | `tensorflow_base.ipynb` |
| <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white" height="20"> | `pytorch_base.ipynb` |

The goal? **Classify images as either a Cat 🐱 or Dog 🐶** while comparing framework APIs, debugging workflows, and model performance.
</details>


---

## 🚀 Overview

This repository demonstrates a complete pipeline for cat vs. dog image classification:

- **Data Handling** – Loading and preprocessing images from the `PetImages` dataset.
- **Model Building** – Custom CNN architectures built with both TensorFlow/Keras and PyTorch.
- **Training & Validation** – Monitoring accuracy and loss to track model performance.
- **Testing** – Evaluating final models on a held-out test set.
- **Iterative Improvement** – Multiple model versions (V1 → V1.1 → V1.2) showing progressive refinement.

---

## 📊 Model Performance
![TensorFlow vd PyTorch](TF_vs_Pts_accuracy.png)

### TensorFlow Models

| Version | Training Accuracy | Validation Accuracy | Test Accuracy | Notes |
|---------|-------------------|---------------------|---------------|-------|
| **V1**  | 89.79%            | 70.06%              | 69.16%        | Initial model, limited data |
| **V1.1**| 82.47%            | 82.59%              | 82.59%        | Improved generalization |
| **V1.2**| 97.33%            | 88.66%              | 88.66%        | Best TF model |

### PyTorch Model

| Version | Avg Training Loss | Training Accuracy | Test Accuracy | Notes |
|---------|-------------------|-------------------|---------------|-------|
| **V1**  | 0.2395            | 90.2%             | 71.0%         | Initial model, limited data |

> ⚠️ **Note:** V1 models (both TF and PyTorch) were trained on a smaller subset of data, which explains the gap between training and test accuracy (overfitting). Versions V1.1 and V1.2 used the full dataset with improved regularization.
---


### TensorFlow Output
![TensorFlow Training Output](TF-output.png)

### PyTorch Output
![PyTorch Training Output](Pth-output.png)

---

## 🔧 Setup & Usage

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- PyTorch
- Jupyter Notebook
- NumPy, Matplotlib, OpenCV, scikit-learn




## 🖥️ Streamlit Web App

Experience the model in action with our interactive web application!


### Features:
- 📤 **Upload any image** and get instant predictions
- 📊 **Confidence scores** with visual probability bars
- 📱 **Responsive design** works on desktop and mobile
- 🔄 **Real-time inference** using the trained model ( Pytorch V1 , Tensoflow V1 , Tensoflow V1.1 , Tensoflow V1.2 )



## 🚀 Quick Start

<details open>
<summary><b>⚡ One-Click Setup</b></summary>

### 1️⃣ Clone & Install
```bash
git clone <your-repo-url>
cd dog_VS_cat_detection
pip install tensorflow torch torchvision jupyter numpy matplotlib opencv-python scikit-learn streamlit
streamlit run app.py
```