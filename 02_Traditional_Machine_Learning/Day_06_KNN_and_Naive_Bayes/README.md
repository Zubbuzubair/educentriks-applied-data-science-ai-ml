# Day 6 – K-Nearest Neighbours (KNN)

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** Traditional Machine Learning  
**Duration:** 1.5 Hours  
**Dataset:** T-ECD Retail Classroom  
**Notebook:** `Day_06_KNN_Student_Practice.ipynb`

## Overview

This session introduces K-Nearest Neighbours (KNN), a supervised machine learning algorithm used for classification. Students will build a simple KNN classifier using selected attributes from the approved T-ECD Retail Classroom dataset.

**Business question:** Can selected attributes of a retail event help classify its recorded interaction type?

This is an event-level classroom exercise. It predicts the recorded `action_type` from attributes of the same event record. It does not predict a customer's future action or establish customer intent.

## Learning objectives

By the end of this session, students should be able to:

- Explain the basic working principle of KNN.
- Explain why feature scaling matters for distance-based algorithms.
- Prepare categorical and numerical features for KNN.
- Train and evaluate a KNN classifier.
- Compare model results using different values of `k`.

## Prerequisites

Students should be comfortable with:

- Python, pandas and basic data preparation.
- Features, target variables and train/test splitting.
- Classification metrics introduced in Day 5.
- Running Jupyter notebooks in the course Python 3.13 environment.

## Concepts covered

### 1. What is KNN?

K-Nearest Neighbours is a supervised learning algorithm. To classify a new observation, it identifies the `k` closest observations in the training data and assigns the class that receives the most votes.

For example, if `k = 5`, the model considers the five nearest training observations and predicts the most frequent class among them.

### 2. Distance and feature scaling

KNN relies on distances between observations. Features with larger numerical ranges can dominate distance calculations if they are not scaled.

The notebook therefore:
- One-hot encodes the categorical fields `subdomain` and `os`.
- Standardises the numerical fields `event_hour` and `event_dayofweek`.
- Performs preprocessing inside a scikit-learn pipeline.

### 3. Choosing k

- A very small `k` can make predictions sensitive to individual observations and noise.
- A larger `k` considers a broader neighbourhood and may smooth predictions.
- The most suitable value depends on the dataset and evaluation results.

Students compare `k = 3, 5, 7, 9` in the notebook. They should report the results they actually obtain rather than assume one value is best.

## Dataset and feature selection

The approved T-ECD Retail Classroom dataset contains event-level records with these documented fields:

| Field | Role in this exercise |
|---|---|
| `timestamp` | Used to derive event hour and day of week |
| `subdomain` | Categorical predictor |
| `os` | Categorical predictor |
| `action_type` | Classification target |
| `user_id` | Excluded identifier |
| `item_id` | Excluded identifier |

The notebook reads the documented fields from Parquet partitions. It samples at most 1,000 records per partition and limits the combined classroom sample to 10,000 rows to keep KNN practical on ordinary laptops.

This is a teaching sample, not a full-dataset performance estimate. The dataset's documented licence is CC BY-NC-SA 4.0. Preserve the required attribution and licence terms when redistributing dataset material.

## Software requirements

Use the course environment: Python 3.13, VS Code/Jupyter and the active `.venv`.

Required packages:

```powershell
python -m pip install pandas pyarrow scikit-learn matplotlib
```

## Dataset folder

The notebook expects the dataset under:

```text
data/
└── T-ECD_Retail_Classroom/
    └── ... Parquet partition files ...
```

If the local folder name or location differs, update `DATA_DIR` in the notebook.

## Practical workflow

1. Import the required libraries.
2. Locate the T-ECD Parquet partitions.
3. Read the required columns and create a reproducible classroom sample.
4. Derive event hour and day of week.
5. Inspect the target distribution.
6. Split features and target using a stratified train/test split.
7. Build a preprocessing and KNN pipeline.
8. Train the model with `k = 5`.
9. Evaluate accuracy, precision, recall, F1-score and the confusion matrix.
10. Compare a few values of `k`.

## Student assignment

Modify the notebook to compare `k = 1` and `k = 15` with the original values.

Submit:
- The completed notebook with executed outputs.
- Evaluation metrics and confusion matrix.
- A comparison of the tested `k` values.
- A short interpretation of model performance and limitations.

## Important modelling limitations

- This is an event-level classification demonstration, not a future-event prediction task.
- The selected predictors are attributes of the same recorded event.
- The sample is designed for classroom execution and is not a full-dataset benchmark.
- Accuracy alone may hide poor performance on less frequent classes.
- Model performance does not establish customer intent or causation.

## Repository placement

Student repository folder:

```text
02_Traditional_Machine_Learning/
└── Day_06_KNN/
    ├── README.md
    └── Day_06_KNN_Student_Practice.ipynb
```

## Completion checklist

- [ ] Notebook runs from top to bottom.
- [ ] Dataset sample and target distribution are inspected.
- [ ] KNN model is trained.
- [ ] Evaluation metrics and confusion matrix are reviewed.
- [ ] Different values of `k` are compared.
- [ ] Business interpretation and limitations are documented.
