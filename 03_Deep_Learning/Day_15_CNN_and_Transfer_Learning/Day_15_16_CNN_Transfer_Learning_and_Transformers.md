# Days 15–16: CNNs, Transfer Learning & Sequence Models (RNN, LSTM, Transformers)

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** 3 – Deep Learning  
**Duration:** 90 Minutes  
**Audience:** Beginners  
**Dataset:** Handwritten Digits (`sklearn.datasets.load_digits`)  

---

## 1. Learning Objectives
By the end of this session, you will be able to:
1. Explain why **Convolutional Neural Networks (CNNs)** are better than standard ANNs for **images**.
2. Describe what `Conv2d`, `MaxPool2d`, and `Flatten` do in plain language.
3. Build, train, and evaluate a simple **CNN** in PyTorch.
4. Explain **Transfer Learning** (reusing a pretrained model instead of training from scratch).
5. Understand **RNNs, LSTMs, Attention, and Transformers** and when to use each.

---

## 2. Part 1: Why CNNs for Images?
In Day 13, we flattened an `8×8` image into a flat list of `64` numbers. That loses **2D spatial information** (which pixels are next to each other).

A **CNN** keeps the image as a 2D grid `(1, 8, 8)` and slides small **filters** across it:
- **`nn.Conv2d`:** Slides small windows (e.g., `3×3`) over the image to detect edges, curves, and shapes.
- **`nn.MaxPool2d`:** Shrinks the image (e.g., `2×2` -> keeps only the strongest signal) so the network is faster and less sensitive to small shifts.
- **`nn.Flatten()`:** Converts the 2D feature maps into a 1D list so a normal `nn.Linear` layer can make the final prediction.

---

## 3. Part 2: Transfer Learning
Training a large image model from scratch takes millions of images and days on GPUs.  
**Transfer Learning** means taking a model already trained on millions of images (like **ResNet**), keeping its early edge/shape layers, and only retraining the final layer on your own small dataset.

---

## 4. Part 3: Sequence Models (RNN, LSTM, Attention & Transformers)
Images are **grids** (use CNNs). Text, audio, and time-series are **sequences** (order matters!):

| Model | How it reads a sequence | Best used for |
|---|---|---|
| **RNN** | Reads one word/step at a time, passing a short memory forward | Very short sequences |
| **LSTM** | An improved RNN with a "long-term memory" gate | Medium sequences, time series |
| **Attention & Transformers** | Looks at **all words at once** and learns which words relate to each other | Modern NLP, ChatGPT/LLMs (Module 4!) |

---

## 5. Knowledge Check
1. Why do we reshape `64` pixels into `(1, 8, 8)` for a CNN?
2. What does `nn.MaxPool2d(2)` do to an `8×8` feature map?
3. What is **Transfer Learning** in one sentence?
4. Why did **Transformers** replace RNNs/LSTMs for modern language models?
