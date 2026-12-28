# Day 14: Deep Learning Regularisation

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** 3 – Deep Learning  
**Duration:** 90 Minutes  
**Audience:** Beginners  
**Dataset:** Handwritten Digits (`sklearn.datasets.load_digits`)  

---

## 1. Learning Objectives
By the end of this session, you will be able to:
1. Explain **underfitting** vs. **overfitting** in plain language.
2. Spot overfitting by comparing **Training Loss** vs. **Validation Loss** on a chart.
3. Apply three common regularisation techniques in PyTorch:
   - **Dropout** (`nn.Dropout`)
   - **Weight Decay / L2 Regularisation** (`weight_decay` in `Adam`)
   - **Early Stopping** (stop training when validation loss stops improving)
4. Compare an unregularised model against a regularised model.

---

## 2. What Is Overfitting?
Imagine a student who memorises the exact answers to 50 practice questions without understanding the concepts:
- On the **practice questions (Training Data)**: they score **100%**.
- On the **real exam (Validation / Test Data)**: they score **poorly** because the questions look slightly different.

In Deep Learning, **regularisation** is any technique that stops the neural network from memorising the training data so it generalises better to new data.

---

## 3. Three Simple Regularisation Tools in PyTorch
| Tool | What it does | How to use it in PyTorch |
|---|---|---|
| **Dropout** | Randomly turns off a percentage of neurons (e.g., 30%) during each training step | `nn.Dropout(0.3)` |
| **Weight Decay (L2)** | Gently penalises very large weights so the model stays simple | `torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)` |
| **Early Stopping** | Stops training automatically when validation loss stops improving | Track `best_val_loss` and `break` if no improvement for `patience` epochs |

---

## 4. Knowledge Check
1. If Training Accuracy is `99.8%` and Test Accuracy is `75.0%`, is the model underfitting or overfitting?
2. Why do we need a **Validation Set** when using Early Stopping?
3. What does `model.eval()` do to `nn.Dropout` layers during testing?
4. What does `weight_decay` in `Adam` do?
