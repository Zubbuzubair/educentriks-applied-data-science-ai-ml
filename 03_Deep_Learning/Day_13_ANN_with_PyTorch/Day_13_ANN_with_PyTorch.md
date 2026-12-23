# Day 13: Artificial Neural Networks (ANN) with PyTorch

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** 3 – Deep Learning  
**Duration:** 90 Minutes  
**Audience:** Beginners  
**Dataset:** Handwritten Digits (`sklearn.datasets.load_digits`)  

---

## 1. Learning Objectives
By the end of this session, you will be able to:
1. Build a **multiclass** Artificial Neural Network (ANN) in PyTorch (predicting 10 classes: digits `0` to `9`).
2. Explain the difference between **binary classification** (`BCELoss` + `Sigmoid`) and **multiclass classification** (`CrossEntropyLoss`).
3. Use **Dropout** (`nn.Dropout`) to reduce overfitting.
4. Train, plot the loss curve, and evaluate the model using accuracy and a 10×10 confusion matrix.

---

## 2. From Day 12 to Day 13
| Concept | Day 12 (Binary) | Day 13 (Multiclass) |
|---|---|---|
| **Dataset** | Breast Cancer (2 classes: `0` or `1`) | Handwritten Digits (10 classes: `0` to `9`) |
| **Output Neurons** | `1` neuron | `10` neurons (one score per digit) |
| **Output Activation** | `Sigmoid` | None needed in the model (`CrossEntropyLoss` handles it) |
| **Loss Function** | `nn.BCELoss()` | `nn.CrossEntropyLoss()` |
| **Target (`y`) dtype** | `torch.float32` | `torch.long` (whole-number class IDs) |

---

## 3. Preventing Overfitting with Dropout
Sometimes a neural network memorises the training data instead of learning general patterns (**overfitting**).  
**Dropout** (`nn.Dropout(0.2)`) randomly turns off 20% of neurons during each training step so the network cannot rely too heavily on any single neuron.

---

## 4. Knowledge Check
1. Why does our output layer have **10 neurons** for the Digits dataset instead of 1?
2. Why do we use `nn.CrossEntropyLoss()` instead of `nn.BCELoss()`?
3. What does `nn.Dropout(0.2)` do during training?
4. When we evaluate on the test set, what does `torch.argmax(logits, dim=1)` do?
