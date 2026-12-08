# Day 08 – Ensemble Methods: Random Forest and Boosting

**Module:** Traditional Machine Learning  
**Duration:** 1.5 hours  
**Dataset:** T-ECD Retail Classroom  
**Environment:** Python 3.13, VS Code/Jupyter, scikit-learn

## 1. Day Overview & Objectives

This session builds on Day 7 Decision Trees and introduces ensemble learning: combining multiple learners to improve predictive performance, stability or robustness.

By the end of the session, students should be able to:
- Explain ensemble learning, bagging and boosting.
- Describe how Random Forest combines decision trees.
- Explain how Gradient Boosting builds models sequentially.
- Compare a Decision Tree, Random Forest and Gradient Boosting classifier.
- Interpret evaluation metrics and feature importance responsibly.

**Prerequisites:** Basic classification workflow, train-test split, Decision Trees, pandas and scikit-learn pipelines.

## 2. Conceptual Deep Dive

### 2.1 Why ensemble methods?

A single model may be sensitive to the training sample or may fail to capture important patterns. Ensemble methods combine multiple learners. The combined result can be more stable or accurate than an individual model, provided the learners contribute useful information.

### 2.2 Bagging

Bagging means **Bootstrap Aggregating**:
1. Create multiple bootstrap samples from the training data by sampling with replacement.
2. Train a separate base learner on each sample.
3. Aggregate their predictions, commonly by voting for classification.

Bagging is especially useful for reducing the variance of unstable learners such as decision trees.

### 2.3 Random Forest

A Random Forest is an ensemble of decision trees. It combines bootstrap sampling with random subsets of candidate features at tree splits. Feature randomness helps reduce correlation between trees; combining less-correlated trees can reduce the variance of the overall prediction.

| Parameter | Purpose |
|---|---|
| `n_estimators` | Number of trees |
| `max_depth` | Maximum depth of each tree |
| `min_samples_leaf` | Minimum samples required in a leaf |
| `max_features` | Candidate features considered at each split |
| `class_weight` | Adjusts class influence during training |

More trees increase computational cost. Greater depth can capture complex patterns but may also increase overfitting risk.

### 2.4 Boosting

Boosting builds an ensemble sequentially. Each new learner is added to improve on patterns or errors remaining in the current ensemble.

Gradient Boosting adds trees to optimise a loss function through gradient-based updates. The `learning_rate` controls the contribution of each stage. A smaller learning rate often requires more estimators.

### 2.5 Bagging vs Boosting

| Aspect | Bagging / Random Forest | Boosting |
|---|---|---|
| Training | Base trees are trained independently | Learners are added sequentially |
| Main mechanism | Bootstrap samples and feature randomness | Later learners improve the current ensemble |
| Common benefit | Reduces variance | Can reduce bias and improve fit |
| Parallelism | Trees can be trained in parallel | Stages depend on earlier stages |
| Caution | Larger forests need more resources | Tuning and noisy patterns require care |

## 3. Practical Implementation & Code

### 3.1 Dataset and prediction task

The student notebook uses the T-ECD Retail Classroom Parquet partitions and these documented fields:
- `timestamp`
- `user_id`
- `item_id`
- `subdomain`
- `action_type`
- `os`

The target is `action_type`. Predictors are `subdomain`, `os`, event hour and event day of week. Raw `user_id` and `item_id` identifiers are excluded.

**Task limitation:** The exercise predicts the recorded `action_type` from attributes of the same event record. It does not predict a customer's next action or establish customer intent or causation.

### 3.2 Workflow

1. Load Parquet partitions.
2. Derive event hour and day-of-week from the timestamp, checking whether the source field is datetime or timedelta.
3. Remove rows missing required target or predictor values.
4. Use a reproducible sample of up to 10,000 rows for classroom execution.
5. Create a stratified 80/20 train-test split.
6. Fit preprocessing within each scikit-learn pipeline.
7. Train a constrained Decision Tree baseline.
8. Train Random Forest and Gradient Boosting classifiers.
9. Compare accuracy, macro F1 and weighted F1.
10. Inspect the confusion matrix and feature importance.

### 3.3 Evaluation metrics

- **Accuracy:** fraction of all predictions that are correct.
- **Macro F1:** mean of class-level F1 scores, giving each class equal weight.
- **Weighted F1:** class-level F1 averaged according to each class's support.

Accuracy alone can hide weak performance on minority classes. Review the classification report and confusion matrix before selecting a model.

### 3.4 Feature importance

Impurity-based feature importance describes each feature's contribution to impurity reduction in the fitted trees. It does not prove that a feature causes the target. It also does not establish fairness, reliability on another population or deployment readiness.

Further analysis may include permutation importance, class-specific error analysis, leakage checks and validation on a genuinely separate time period or population.

### 3.5 Common pitfalls and best practices

| Pitfall | Better practice |
|---|---|
| Comparing models on different test sets | Use the same split |
| Using accuracy alone | Include macro F1 and class-level metrics |
| Fitting preprocessing before splitting | Keep transformations inside the pipeline |
| Assuming more trees always solve poor performance | Tune and inspect errors |
| Treating feature importance as causality | Describe it as model-based importance |
| Calling event classification next-action prediction | State the prediction task accurately |
| Using raw identifiers without justification | Exclude them from this introductory exercise |

## 4. Real-World Case Study

### E-commerce event classification

An e-commerce analytics team wants to classify recorded platform events into event categories using available event attributes. It compares a constrained Decision Tree, Random Forest and Gradient Boosting classifier.

The team reviews macro F1, weighted F1, accuracy and class-level confusion patterns. If important classes are confused, it investigates the data and task definition rather than relying only on an overall score.

This exercise does not demonstrate future customer behaviour prediction.

## 5. Hands-On Exercise & Challenge

**Assignment:** Compare tree-based ensemble classifiers.

Students should:
1. Run the notebook.
2. Record metrics for all three models.
3. Change Random Forest `n_estimators` and `max_depth`, one at a time.
4. Compare Gradient Boosting learning rates.
5. Select a model using metrics and error patterns.
6. Write a short business interpretation.

**Expected output**
- Comparison table with accuracy, macro F1 and weighted F1.
- Confusion matrix for the selected model.
- Brief interpretation of class-level errors.
- A note explaining why feature importance is not causal evidence.

**Hint:** Keep the random seed and test set fixed. Change one hyperparameter at a time. Record training time as well as predictive metrics.

## 6. Knowledge Check

1. **What does bagging stand for?**  
   Bootstrap Aggregating: training learners on bootstrap samples and aggregating their predictions.

2. **How does Random Forest differ from a single Decision Tree?**  
   It combines many trees trained using bootstrap samples and random feature selection.

3. **What is the main difference between bagging and boosting?**  
   Bagging trains base learners independently; boosting adds learners sequentially to improve the current ensemble.

4. **Why is macro F1 useful for imbalanced classification?**  
   It gives each class equal weight, making minority-class performance more visible.

5. **Does high feature importance mean a feature causes the target?**  
   No. It indicates contribution within the fitted model, not causation.

## Suggested 90-minute delivery

| Segment | Time | Focus |
|---|---:|---|
| Concepts | 15 min | Ensemble idea, bagging and boosting |
| Instructor walkthrough | 40 min | Baseline, Random Forest and Gradient Boosting |
| Hands-on modification | 20 min | Hyperparameter changes |
| Business interpretation | 15 min | Metrics, confusion matrix and limitations |

## Student deliverables
- Completed `Day_08_Ensemble_Methods_Student_Practice.ipynb`
- Model comparison table
- Confusion matrix
- Short business interpretation
