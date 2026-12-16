# Day 11: Advanced Model Validation

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** Traditional Machine Learning  
**Duration:** 1.5 hours  
**Dataset:** TabReD Delivery ETA  
**Tools:** Python 3.13.x, Jupyter Notebook, NumPy, pandas, scikit-learn

---

## 1. Day Overview & Objectives

Model validation estimates how well a trained model is likely to perform on data it has not seen. A model can achieve an attractive score on one split and perform poorly when the sample changes or when it is deployed.

By the end of this session, students should be able to:

- Explain holdout validation and its limitations.
- Apply K-Fold cross-validation to a training partition.
- Choose validation strategies based on the structure of the data.
- Prevent preprocessing leakage with scikit-learn pipelines.
- Compare models while preserving an untouched final test set.

**Prerequisites:** Basic familiarity with regression, train/validation/test partitions, scikit-learn estimators and RMSE.

## 2. Conceptual Deep Dive

### 2.1 Why validation matters

A delivery company builds a model to estimate delivery time. A random sample may contain an unusually easy mix of orders. A score on that sample may overstate how well the model will perform on future operational data.

The important question is not simply whether the model fits the available data. It is whether the evaluation design represents the conditions under which predictions will be made.

### 2.2 Holdout validation

- **Training partition:** used to fit model parameters.
- **Validation partition:** used to compare models and make tuning decisions.
- **Test partition:** held back for a final evaluation after model selection.

The test partition is not another validation set. Repeatedly checking test performance and changing the model in response makes the test set part of development and weakens its independence.

### 2.3 K-Fold cross-validation

K-Fold divides the available training data into *k* folds. For each iteration, one fold is used for evaluation and the remaining folds are used for fitting. The process repeats until each fold has served as the evaluation fold once.

For five-fold cross-validation:
1. Divide the training partition into five folds.
2. Fit on four folds and evaluate on the fifth.
3. Repeat five times, rotating the evaluation fold.
4. Calculate the average score and variation across folds.

The mean gives a broader view than one split. The standard deviation helps show how sensitive the score is to the particular observations held out.

Cross-validation does not automatically fix a poor evaluation design. The folds must still reflect the way the model will encounter new data.

### 2.4 Selecting the validation strategy

| Strategy | Use it when | Example |
|---|---|---|
| KFold | Observations are sufficiently independent and no group/time rule is required | General regression benchmark |
| StratifiedKFold | Classification and class proportions should be preserved | Fraud vs non-fraud classification |
| GroupKFold | Multiple observations belong to the same entity | Customer, patient, store or device records |
| TimeSeriesSplit | Predictions concern future observations | Demand or delivery forecasting |

Do not use StratifiedKFold as a default regression strategy. Do not use random K-Fold for time-dependent data if it allows future information to influence past predictions.

### 2.5 Data leakage

Data leakage occurs when information unavailable at prediction time influences model fitting or evaluation.

For example, fitting a scaler on the entire dataset before cross-validation allows information from evaluation folds to influence preprocessing. Instead, put imputation, scaling and the estimator inside a scikit-learn `Pipeline`. Each fold then fits preprocessing using only its training portion.

### 2.6 Interpreting scores

- **Mean CV RMSE:** average error across folds.
- **CV RMSE standard deviation:** fold-to-fold variation.
- **Validation RMSE:** performance on the supplied validation partition after candidate selection.
- **Test RMSE:** final estimate on the untouched test partition.

A lower mean with much higher variation may warrant further investigation. Consider business context and deployment conditions rather than selecting a model from one number alone.

## 3. Practical Implementation & Code

### 3.1 TabReD data and split information

Previously inspected arrays:

| Array | Shape | Verified description |
|---|---:|---|
| `x_num.npy` | (416451, 221) | Numerical features |
| `x_bin.npy` | (416451, 1) | Binary feature |
| `x_cat.npy` | (416451, 1) | Integer-coded categorical feature; mapping not established |
| `x_meta.npy` | (416451, 2) | Metadata; column meanings not established |
| `y.npy` | (416451,) | Regression target; unit/transformation not established |

Default split sizes:

| Partition | Rows |
|---|---:|
| Train | 279,415 |
| Validation | 34,174 |
| Test | 36,927 |

The supplied default indices cover rows 0–350,515. The remaining 65,935 rows are not referenced. Preserve the supplied partitions and do not reassign unused rows.

For the classroom baseline, use `x_num` and `x_bin`. Exclude `x_cat` and `x_meta` until their encodings and meanings are verified.

### 3.2 Load and validate

The companion student notebook contains complete code to load arrays, check dimensions, verify index bounds and confirm that the supplied partitions do not overlap.

```python
X_num = np.load(DATA_DIR / "x_num.npy")
X_bin = np.load(DATA_DIR / "x_bin.npy")
y = np.load(DATA_DIR / "y.npy")

train_idx = np.load(DATA_DIR / "splits/default/train.npy")
val_idx = np.load(DATA_DIR / "splits/default/val.npy")
test_idx = np.load(DATA_DIR / "splits/default/test.npy")

X = np.concatenate([X_num, X_bin], axis=1)
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]
```

### 3.3 K-Fold with a pipeline

```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import Ridge

kf = KFold(n_splits=5, shuffle=True, random_state=42)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=1.0))
])

results = cross_validate(
    model,
    X_train,
    y_train,
    cv=kf,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

fold_rmse = -results["test_score"]
print("Mean CV RMSE:", fold_rmse.mean())
print("RMSE standard deviation:", fold_rmse.std())
```

Scikit-learn uses negative values for loss scorers because its scoring convention assumes larger values are better. Multiplying by -1 returns positive RMSE.

### 3.4 Model comparison and final evaluation

The student notebook compares Ridge Regression and a constrained Random Forest using the same folds. These are teaching candidates, not claimed optimal models.

After choosing a candidate using cross-validation, fit it on the complete supplied training partition and evaluate it on the supplied validation partition. Finish model selection before evaluating the test partition.

**Target interpretation caution:** The available metadata confirms a regression task and RMSE metric, but not the target's business unit or transformation. Report RMSE on the stored target scale. Do not describe it as minutes or hours.

## 4. Real-World Case Study: Delivery ETA

A logistics company wants to estimate delivery time to improve customer communication and operational planning.

The correct validation strategy depends on how the model will be used:
- If predicting independent new orders, a random holdout or K-Fold design may be reasonable.
- If predicting for entirely new customers or stores, entities must be separated between training and evaluation.
- If predicting future periods, evaluation should preserve time order.

The available TabReD classroom arrays do not expose verified group identifiers or timestamp metadata in the inspected files. Therefore, the notebook implements K-Fold on the supplied training partition and discusses GroupKFold and TimeSeriesSplit conceptually rather than using undocumented fields.

## 5. Hands-On Exercise & Challenge

**Assignment: Evaluate model stability**

1. Run five-fold cross-validation for Ridge Regression.
2. Record mean and standard deviation of RMSE.
3. Change the number of folds to three and compare.
4. Try Ridge `alpha` values 0.1 and 10.0.
5. Compare cross-validation results with the supplied validation score.
6. Explain why the test partition must not be used repeatedly for tuning.

**Expected output:** A comparison table containing model, fold count, mean CV RMSE, CV standard deviation, validation RMSE and a short recommendation.

**Hint:** Keep the random seed and training partition unchanged while comparing configurations. Put all learned preprocessing inside the pipeline.

## 6. Knowledge Check

1. **Why use cross-validation instead of one holdout split?**  
   It evaluates performance across several partitions and shows both average performance and fold-to-fold variation.

2. **What does high variation across folds suggest?**  
   The measured performance is sensitive to which observations are held out.

3. **Why should preprocessing be inside a pipeline?**  
   Each fold must learn preprocessing parameters only from its own training portion.

4. **When is GroupKFold appropriate?**  
   When multiple observations belong to the same entity and that entity must not appear in both training and evaluation folds.

5. **Why preserve an untouched test set?**  
   It provides a final evaluation after model selection without repeatedly influencing development decisions.

---

**Session takeaway:** Validation is not simply a scikit-learn function call. It is an evaluation design that must reflect how data is generated and how predictions will be used in the business process.
