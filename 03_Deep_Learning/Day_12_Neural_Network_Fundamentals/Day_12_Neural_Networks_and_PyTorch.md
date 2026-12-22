# Day 12: Neural Network Fundamentals & ANN with PyTorch

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** 3 – Deep Learning  
**Duration:** 90 Minutes  
**Audience:** Beginners  
**Dataset:** Breast Cancer Wisconsin (`sklearn.datasets.load_breast_cancer`)  

---

## 1. Learning Objectives
By the end of this session, you will be able to:
1. Explain what an **Artificial Neural Network (ANN)** is and how it differs from Logistic Regression.
2. Describe the building blocks of a neural network: **inputs, weights, bias, activation functions (ReLU, Sigmoid), and layers**.
3. Explain **forward pass**, **loss function**, **backpropagation**, and **gradient descent** in plain language.
4. Build, train, and evaluate a simple 2-layer neural network in **PyTorch**.
5. Compare a neural network against a simple baseline (`DummyClassifier`) using accuracy and a confusion matrix.

---

## 2. Why Neural Networks?
In earlier sessions, we used **Logistic Regression** to draw a straight line (or flat boundary) between classes.  
When data has complex, non-linear patterns, a single straight line is not enough.

A **Neural Network** stacks multiple simple units (neurons) together into layers so it can learn curved, flexible decision boundaries automatically.

---

## 3. How a Single Neuron Works
A single neuron takes input numbers ($x_1, x_2, \dots$), multiplies each by a **weight** ($w_1, w_2, \dots$), adds a **bias** ($b$), and passes the result through an **activation function**:

1. **Weighted Sum:** $z = (w_1 x_1 + w_2 x_2 + \dots) + b$
2. **Activation Function:** $\hat{y} = \text{activation}(z)$

### Common Activation Functions
| Activation | What it does | Where we use it |
|---|---|---|
| **ReLU** (`nn.ReLU()`) | Keeps positive numbers, turns negative numbers into `0` | Hidden layers (fast and simple) |
| **Sigmoid** (`nn.Sigmoid()`) | Squashes any number into a probability between `0` and `1` | Output layer for binary (Yes/No) classification |

---

## 4. How a Neural Network Learns (The Training Loop)
Training a neural network repeats 4 simple steps for each **epoch** (one full pass through the training data):

1. **Forward Pass:** Send inputs `X` through the network to get predictions.
2. **Calculate Loss:** Measure how wrong the predictions are (e.g., `BCELoss` for binary classification).
3. **Backpropagation (`loss.backward()`):** Figure out how much each weight contributed to the error.
4. **Update Weights (`optimizer.step()`):** Adjust the weights slightly in the direction that reduces the error.

---

## 5. Key Terms to Remember
- **Tensor:** PyTorch's version of a NumPy array (needed for PyTorch models).
- **Epoch:** One complete pass over the entire training dataset.
- **Learning Rate (`lr`):** How big a step the optimizer takes when updating weights (too big = unstable, too small = slow).
- **Feature Scaling (`StandardScaler`):** Neural networks train much better when all input features are on a similar scale (mean 0, standard deviation 1).

---

## 6. Knowledge Check
1. Why do we scale features before training a neural network?
2. What does the **ReLU** activation function do?
3. What is the difference between `loss.backward()` and `optimizer.step()`?
4. Why do we compare our neural network against a `DummyClassifier` baseline?
