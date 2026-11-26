
# Ablation Study of CNN Architectures on MNIST

A scientific evaluation of Convolutional Neural Network (CNN) components for handwritten digit classification, including ablation studies and error analysis.

## 📌 Overview
This repository contains a PyTorch implementation of a CNN for the MNIST dataset. The goal is to demonstrate a rigorous scientific approach to model development, moving beyond a simple baseline to understand the impact of various architectural components through an ablation study.

## 📊 Ablation Study Results
The baseline model was compared against variants where specific components were removed or added.

| Model Variant | Final Validation Accuracy | Observation |
| :--- | :---: | :--- |
| **Baseline (Proposed)** | 98.95% | Best balance of learning and generalization. |
| Without Dropout | 98.95% (Overfitted) | Training accuracy reached 99.34%, but validation loss increased, indicating overfitting. |
| Without BatchNorm | **99.18%** | Highest accuracy on this simple dataset, though BN is crucial for deeper networks. |
| With Data Augmentation | 98.82% | Train accuracy dropped (96.88%), showing the model did not memorize the data. |

## 🔍 Error Analysis
Out of 10,000 test images, the baseline model misclassified only **105 images** (approx. 1%). Visual inspection reveals the failures are primarily due to:
1. **Visual Ambiguity:** e.g., handwritten 3s that closely resemble 5s.
2. **Atypical Handwriting:** e.g., a 2 written with sharp angles looking like a 4.

## 🚀 How to Use
1. Clone the repository:
   ```bash
   git clone https://github.com/s-sohrab/Ablation-Study-of-CNN-Architectures-on-MNIST.git
Install dependencies:

bash
pip install -r requirements.txt
Run the Jupyter Notebook to train the models and reproduce the results.

📁 Project Structure
MNIST_CNN_Ablation_Study.ipynb: Full training, ablation, and error analysis pipeline.

mnist_baseline_cnn.pth: Saved weights of the baseline model.

requirements.txt: Python dependencies.

📜 License
MIT License
