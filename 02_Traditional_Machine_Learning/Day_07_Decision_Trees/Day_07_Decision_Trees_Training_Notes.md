# Day 7 – Decision Tree Classification

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** Traditional Machine Learning  
**Duration:** 1.5 hours  
**Dataset:** T-ECD Retail Classroom  
**Student notebook:** `Day_07_Decision_Trees_Student_Practice.ipynb`

## 1. Day overview and objectives

This session introduces decision trees for classification. Students use the approved T-ECD Retail Classroom dataset and the same event-level target and predictors used in the Day 5 and Day 6 exercises.

By the end of the session, students should be able to:

- Explain how a decision tree makes predictions through sequential feature-based splits.
- Describe Gini impurity and the purpose of split selection.
- Train and evaluate a Decision Tree classifier using scikit-learn.
- Explain how tree depth and minimum leaf size influence model complexity.
- Interpret feature importance without making causal claims.

**Business question:** Can attributes of a recorded retail event help classify its `action_type`?

> Scope limitation: this is event-level classification of the recorded interaction type from attributes on the same event record. It is not a model of a customer's next action and does not establish customer intent.

## 2. Conceptual deep dive

### 2.1 What is a decision tree?

A decision tree is a supervised learning algorithm that learns a sequence of decision rules from labelled examples.

Its structure has three main parts:

- **Root node:** the first split in the tree.
- **Decision/internal nodes:** questions or conditions applied to a feature.
- **Branches:** outcomes of those conditions.
- **Leaf nodes:** final predicted classes.

A retail example might ask whether an event's `subdomain` belongs to a particular category, then apply another condition to `os` or a time-derived feature. The model follows the learned branches until it reaches a leaf and returns a class.

### 2.2 Gini impurity

Gini impurity measures how mixed the class labels are at a node. A node containing only one class has zero impurity. A node containing a mixture of classes has higher impurity.

A decision tree evaluates candidate splits by measuring the weighted impurity of the resulting child nodes. A good split reduces impurity relative to the parent node.

### 2.3 Controlling tree complexity

A tree can keep splitting until it memorises very specific patterns in its training data. This can produce excellent training performance but poor performance on unseen observations.

Important controls include:

| Parameter | Purpose |
|---|---|
| `max_depth` | Limits the number of levels in the tree |
| `min_samples_split` | Sets the minimum records required before a node can split |
| `min_samples_leaf` | Sets the minimum records required in a leaf |
| `criterion` | Defines the split-quality measure, such as Gini impurity or entropy |

For the classroom baseline, the notebook uses `max_depth=5` and `min_samples_leaf=20`. These are starting settings for demonstration, not proven optimal values.

### 2.4 Decision trees compared with KNN and Naive Bayes

| Aspect | KNN | Naive Bayes | Decision Tree |
|---|---|---|---|
| Main approach | Neighbour similarity | Class probabilities | Sequential decision rules |
| Main mechanism | Distance and voting | Bayes' theorem | Feature-based splits |
| Important consideration | Scaling and choice of *k* | Conditional-independence assumption | Tree depth and leaf size |
| Interpretability | Depends on neighbour examples | Probabilistic explanation | Rules can be inspected directly |

## 3. Practical implementation

### Dataset and feature selection

The notebook uses the T-ECD Retail Classroom Parquet partitions.

| Role | Column |
|---|---|
| Target | `action_type` |
| Categorical predictors | `subdomain`, `os` |
| Numerical predictors | `event_hour`, `event_day_of_week` |
| Excluded identifiers | `user_id`, `item_id` |

The notebook follows the Day 6 loading pattern: sample up to 1,000 records from each partition, then cap the combined classroom sample at 10,000 records.

### Timestamp handling

The T-ECD schema identifies `timestamp` as a duration (`duration[us]`). The notebook checks the loaded dtype before deriving features:

- For `timedelta`, `event_hour` is the hour component and `event_day_of_week` is elapsed days modulo 7.
- For `datetime64`, `event_hour` is the clock hour and `event_day_of_week` is the calendar weekday.

The code works on `model_data = events.copy()` so the loaded `events` DataFrame is preserved. It does not try to convert an already-datetime column into a timedelta.

### Model workflow

1. Load the Parquet partitions and take a reproducible sample.
2. Derive the two time-related features.
3. Remove records missing selected features or target.
4. Create a stratified 80/20 train/test split.
5. One-hot encode `subdomain` and `os`.
6. Train a `DecisionTreeClassifier` with Gini criterion, depth limit and minimum leaf size.
7. Evaluate accuracy, macro F1, weighted F1, classification report and confusion matrix.
8. Inspect feature importance and a shallow visualisation of the fitted tree.

The preprocessing steps are inside a scikit-learn pipeline, so the encoder is fitted on the training data rather than the held-out test data.

### Why scaling is not used

KNN uses distances, so feature scales can materially affect its neighbour calculations. A decision tree splits on feature thresholds and does not use distance calculations. Numerical standardisation is therefore not required for this tree model.

## 4. Real-world case study

A retailer wants to understand whether the available attributes of an event record can help distinguish the recorded interaction category.

The model receives the selected fields from an event record and predicts its recorded `action_type`. A decision tree is useful for teaching because its sequence of rules can be inspected and discussed.

Business interpretation must remain within the evidence available. The model does not demonstrate what a customer will do next, why the customer acted, or whether changing a feature would change behaviour.

## 5. Hands-on exercise and challenge

**Assignment title:** Explore decision-tree complexity.

Change `max_depth` from 5 to 3 and then to 8. Retrain the classifier and compare the test-set accuracy and macro F1.

Students should report:

- Whether the deeper tree improves held-out performance.
- Whether the deeper tree is more difficult to interpret.
- The five highest feature-importance values.
- One limitation of the model and its selected predictors.

**Expected output:**
- Executed notebook.
- Classification report and confusion matrix.
- Feature-importance table or chart.
- Short comparison and business interpretation.

**Hint:** Keep the same train/test split while comparing depth settings. Do not use the test set to repeatedly tune the model and then present it as an unbiased final evaluation.

## 6. Common pitfalls and best practices

- **Timestamp conversion:** Check the dtype before conversion. Do not apply `pd.to_timedelta()` to a `datetime64` series.
- **Empty modelling data:** Check `events.shape` before feature engineering and `model_data.shape` after dropping missing values.
- **Data leakage:** Keep encoders and imputers inside the pipeline so they are fitted on training data only.
- **Overfitting:** Avoid assuming that a deeper tree is automatically better.
- **Feature importance:** Impurity-based importance describes how the fitted tree used features; it does not establish causation or business impact.
- **Metric selection:** Accuracy alone may conceal weak performance on minority classes. Review macro F1 and per-class recall.
- **Scope of claims:** Describe this as event-level classification of recorded `action_type`, not future customer-action prediction.

## 7. Knowledge check

1. What does an internal node represent in a decision tree?
2. What does Gini impurity measure?
3. Why can an unrestricted decision tree overfit?
4. Why is feature scaling generally unnecessary for decision trees?
5. Why should feature importance not be interpreted as causation?

## 8. Session deliverable

`Day_07_Decision_Trees_Student_Practice.ipynb`

Students submit the executed notebook with model metrics, confusion matrix, feature-importance output and a short interpretation.
