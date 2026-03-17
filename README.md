# ViT_MoE

## Overview

This project implements a **Vision Transformer (ViT)** model and explores basic ideas of **Mixture-of-Experts (MoE)** for image classification.

The goal is to:

* Build and understand transformer-based vision models
* Experiment with model performance on datasets like CIFAR
* Analyze efficiency and scalability

---

## Repository Structure

```
ViT_MoE/
│
├── ViT_Basic/
│   ├── models/        # Model definitions
│   ├── benchmark/     # Benchmark scripts
│   ├── output/        # Results and logs
│   ├── train.py       # Training script
│   └── eval.py        # Evaluation script
│
├── .gitignore
└── README.md
```

---

## Usage

### Train

```
python ViT_Basic/train.py
```

### Evaluate

```
python ViT_Basic/eval.py
```

---

## Notes

* Datasets and virtual environments are not included
* Install required libraries before running the code
