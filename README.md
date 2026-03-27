# 🧠 Neural Network from Scratch for Classification & Regression

### Machine Learning Project (2025/2026)

---

## 👥 Authors

- Shaikh Asif Hossain  
- Israel Fitsum Yohannes  

**Team:** Spice-Devs  
**Program:** MSc Computer Science (AI Curriculum)  
**Course:** Machine Learning (Code: 654AA)

---

## 📌 Abstract

This project presents the implementation of an **Artificial Neural Network built entirely from scratch**, without using deep learning frameworks.

The model is capable of solving:

- 🔹 Classification tasks (Monks datasets)  
- 🔹 Regression tasks (CUP dataset)

We explored multiple architectures and applied systematic hyperparameter tuning using grid search and cross-validation to achieve strong performance and generalization.

---

## 🎯 Objectives

- Implement a neural network from scratch  
- Solve both classification and regression problems  
- Perform hyperparameter tuning  
- Evaluate models using appropriate metrics  
- Analyze convergence and generalization  

---

## ⚙️ Tech Stack

- Python  
- NumPy  
- Pandas  
- Matplotlib  

---


---

## 🧪 Methodology

### Neural Network Features

- Feedforward fully connected architecture  
- Manual implementation of:
  - Forward propagation  
  - Backpropagation  
  - Gradient descent  

---

### Activation Functions

| Function | Usage |
|----------|------|
| Sigmoid | Monks |
| ReLU | CUP |
| Linear | Output layer (regression) |

---

### Optimization

- Batch Gradient Descent  
- Momentum (CUP)  

---

### Weight Initialization

- Random initialization  
- Xavier initialization (for stable convergence)  

---

## 📊 Data Preprocessing

### Monks Dataset

- One-hot encoding for categorical features  
- Minimal preprocessing  

---

### CUP Dataset

- Normalization applied to inputs and targets  
- Denormalization before computing final error  

Dataset split:
- 70% Training  
- 15% Validation  
- 15% Internal Test  

---

## 🧠 Model Architectures

### 🟢 Monks (Classification)

- 2-layer MLP (1 hidden layer)  
- Hidden units:
  - 3 (Monks-1 & Monks-2)  
  - 4 (Monks-3)  
- Activation: Sigmoid  
- Learning rate: 0.1  
- Loss: MSE  
- L2 regularization applied for Monks-3  

---

### 🔵 CUP (Regression)

- 3 hidden layers  
- Architecture: 256 → 128 → 64  
- Activation:
  - ReLU (hidden layers)  
  - Linear (output)  
- Learning rate: 0.001  
- Momentum: 0.8  
- Epochs: 4000  
- Regularization:
  - L2 (λ = 0.001)  
  - Dropout  
- Initialization: Xavier  

---

## 🔍 Hyperparameter Tuning

- Coarse Grid Search  
- Refined Grid Search  
- 5-Fold Cross Validation  
- Early stopping based on validation error  

---

## 📈 Evaluation Metrics

### Monks

- Mean Squared Error (MSE)  
- Accuracy  

### CUP

- Mean Euclidean Error (MEE)  

---

## 📊 Results

### 🟢 Monks Results

| Dataset  | Performance |
|----------|------------|
| Monks-1  | 100% accuracy |
| Monks-2  | 100% accuracy |
| Monks-3  | Improved with L2 regularization |

---

### 🔵 CUP Results

| Metric            | Value    |
|------------------|---------|
| Training MEE     | 18.6024 |
| Validation MEE   | 21.1092 |
| Test MEE         | 21.9178 |

---

## 📉 Key Observations

- Simple datasets require small networks  
- Complex datasets require deeper architectures  
- Regularization improves generalization  
- Xavier initialization stabilizes training  
- Learning rate strongly affects convergence  

---

## 🚧 Challenges

- Selecting optimal learning rates  
- Preventing overfitting  
- Stabilizing training  
- Designing appropriate architectures  

---

## 🏁 Final Output
results/Spice-Devs_ML-CUP25-TS.csv


---

## 📚 References

1. Wong et al. (2024) – Weight Initialization Methods  
2. Thrun (1991) – The Monks Problems  

---

## 🙏 Acknowledgments

Special thanks to **Professor Alessio Micheli** for guidance and support.

---

## 📌 Conclusion

- Neural networks can be effectively implemented from scratch  
- Model design must match problem complexity  
- Hyperparameter tuning is critical  
- Strong performance can be achieved without high-level frameworks  

---

## 🚀 Future Work

- Mini-batch gradient descent  
- Advanced optimizers (Adam, RMSProp)  
- Convolutional neural networks  
- Improved feature engineering  

---
