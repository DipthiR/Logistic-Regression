# Logistic-Regression

# Logistic Regression from Scratch 🧠✨

This project implements **Logistic Regression** completely from scratch in Python using only **NumPy**.  
It supports:
- Binary classification  
- Mini-batch gradient descent  
- L2 regularization  
- Loss tracking  

---

## 📌 Overview
Logistic Regression is a **classification algorithm** that predicts the probability of an input belonging to a class.  
It uses the **sigmoid function** to squash values between 0 and 1, making it perfect for **Yes/No** problems.

Example:  
- Will a student **pass (1)** or **fail (0)** an exam based on study hours?

---

## ⚡ Steps in the Model
1. **Initialize** weights & bias  
2. **Sigmoid function** → squash values between 0 and 1  
3. **Prediction** →  
   \[
   \hat{y} = \sigma(XW + b)
   \]  
4. **Loss function (Binary Cross-Entropy):**  
   \[
   J(W, b) = -\frac{1}{m}\sum [y \log \hat{y} + (1-y)\log(1-\hat{y})]
   \]  
5. **Gradient Descent** to update weights & bias  
6. **Repeat** until convergence  
7. **Predict** with threshold (0.5)  

---

## 🛠️ Code Example
```python
from logistic_scratch import LogisticScratch
import numpy as np

# Sample dataset: hours studied vs pass/fail
X = np.array([[1],[2],[3],[4],[5],[6]])  # hours studied
y = np.array([0,0,0,1,1,1])              # 0 = Fail, 1 = Pass

# Train the model
model = LogisticScratch(lr=0.1, n_iter=5000, verbose=True)
model.fit(X, y)

# Predictions
print("Probabilities:", model.predict_proba(X).round(3))
print("Predictions:", model.predict(X))
