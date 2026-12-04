# Day 7 – Naive Bayes Classification

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Module:** Traditional Machine Learning  
**Duration:** 1.5 hours  
**Dataset:** T-ECD Retail Classroom  
**Notebook:** `Day_07_Naive_Bayes_Student_Practice.ipynb`

## 1. Session overview

This session introduces Naive Bayes as a probabilistic classification algorithm. Students use the T-ECD Retail Classroom dataset to classify the recorded `action_type` from selected attributes of the same event record.

This is an event-level classroom exercise. It does not predict a customer's future action or establish customer intent.

## 2. Learning objectives

By the end of the session, students should be able to:

- Explain Bayes' theorem and conditional probability.
- Describe the conditional-independence assumption made by Naive Bayes.
- Explain the difference between Gaussian Naive Bayes and a distance-based method such as KNN.
- Prepare the approved T-ECD features, train a Gaussian Naive Bayes classifier and evaluate its output.
- Interpret precision, recall, F1-score and a confusion matrix.

## 3. Core concepts

### Bayes' theorem

Bayes' theorem updates the probability of a class after observing evidence. In classification, the model estimates the probability of each possible class given the input features, then selects a class according to its estimated probability.

<LearningViz type_id="BAYES_THEOREM" />

### The Naive Bayes assumption

Naive Bayes assumes that input features are conditionally independent given the class. In practical terms, once the class is known, the model treats each feature's contribution as independent of the others.

This assumption simplifies probability calculations. Real features may be related, so the assumption is a modelling simplification rather than a guarantee about the dataset.

### Gaussian Naive Bayes

Gaussian Naive Bayes is suitable when numerical features are modelled using a Gaussian (normal) distribution within each class. In this session:

- `event_hour` and `event_day_of_week` are numerical inputs.
- `subdomain` and `os` are categorical inputs, one-hot encoded before modelling.
- The classifier is `sklearn.naive_bayes.GaussianNB`.

### Naive Bayes compared with KNN

| Aspect | KNN | Gaussian Naive Bayes |
|---|---|---|
| Main idea | Uses nearby training observations | Uses class-conditional probabilities |
| Core mechanism | Distance and neighbour voting | Bayes' theorem and feature likelihoods |
| Key assumption | Distance is meaningful after suitable representation/scaling | Features are conditionally independent given the class; numerical features follow Gaussian distributions |
| Training behaviour | Stores training observations for neighbour search | Estimates class priors and feature distributions |
| Main sensitivity | Feature scaling, distance metric and choice of *k* | Distribution assumptions and feature dependence |

## 4. Dataset and feature preparation

The approved dataset is T-ECD Retail Classroom. The notebook reads the documented fields:

- `timestamp`
- `user_id`
- `item_id`
- `subdomain`
- `action_type`
- `os`

The modelling target and predictors are kept consistent with the Day 5 and Day 6 classroom exercises:

| Role | Column |
|---|---|
| Target | `action_type` |
| Categorical predictors | `subdomain`, `os` |
| Numerical predictors | `event_hour`, `event_day_of_week` |
| Excluded identifiers | `user_id`, `item_id` |

### Important timestamp handling

The timestamp representation can be duration (`timedelta`) or datetime (`datetime64`) depending on how the Parquet data is loaded. The notebook checks the actual dtype:

- For duration data, it derives the hour component and elapsed day index modulo 7.
- For datetime data, it derives clock hour and calendar weekday.

Do not blindly call `pd.to_datetime()` or `pd.to_timedelta()` on an already-converted incompatible dtype. Do not overwrite `events` during feature engineering; create `model_data = events.copy()`.

## 5. Practical workflow

1. Load a reproducible sample: at most 1,000 rows per Parquet partition, with a final cap of 10,000 rows.
2. Derive the timestamp features using the dtype-aware code in the notebook.
3. Remove records missing any selected predictor or target.
4. Create a stratified 80/20 train/test split using `random_state=42`.
5. One-hot encode categorical predictors and impute missing values within a preprocessing pipeline.
6. Train `GaussianNB`.
7. Evaluate accuracy, macro F1, weighted F1, classification report and confusion matrix.
8. Compare against a `DummyClassifier(strategy="most_frequent")` baseline.

The preprocessing pipeline is fitted on the training data as part of the model pipeline to avoid fitting transformations on the held-out test data.

## 6. Business interpretation

A retailer may use interaction classification as one component of event analytics. However, this exercise uses attributes recorded on the same event. The output should be described as classification of the recorded event category, not prediction of future customer behaviour.

Students should inspect class-level recall and precision. If the target classes are imbalanced, accuracy alone may conceal weak performance on less frequent classes.

## 7. Hands-on assignment

**Assignment title:** Evaluate a probabilistic interaction classifier.

**Tasks:**
- Run the Gaussian Naive Bayes notebook.
- Compare it with the most-frequent baseline.
- Identify the class with the lowest recall.
- Explain the conditional-independence assumption using two selected predictors.
- State one limitation of the selected features and one reason the model may not generalise.

**Expected output:**
- Executed notebook.
- Accuracy, macro F1 and weighted F1.
- Confusion matrix and baseline comparison.
- Short written interpretation.

**Hint:** Start with the target distribution. If classes are imbalanced, compare macro F1 and weighted F1 rather than relying only on accuracy.

## 8. Common pitfalls and best practices

- **Timestamp conversion:** Inspect `events["timestamp"].dtype` before conversion. Duration and datetime values require different feature extraction.
- **Empty model data:** Check `events.shape` before feature engineering and `model_data.shape` after `dropna()`. Preserve the original loaded DataFrame.
- **Data leakage:** Fit imputers and encoders inside the pipeline using training data only.
- **Metric selection:** Report class-level precision and recall, not just accuracy.
- **Assumption awareness:** One-hot encoding makes categorical fields usable as numeric indicators; it does not make the Naive Bayes independence assumption automatically true.
- **Scope of claims:** This is a sampled event-level classroom model, not a validated production customer-behaviour model.

## 9. Knowledge check

1. What does Bayes' theorem calculate?
2. What is the conditional-independence assumption?
3. What distribution does Gaussian Naive Bayes assume for numerical features within each class?
4. Why are `subdomain` and `os` one-hot encoded?
5. Why should model performance be compared with a baseline?

## 10. Session deliverables

- `Day_07_Naive_Bayes_Student_Practice.ipynb`
- Completed evaluation metrics and confusion matrix.
- Short business interpretation and limitations statement.
