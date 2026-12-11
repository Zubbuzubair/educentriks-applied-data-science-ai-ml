# Day 09 – Support Vector Machines (SVM)

**Module:** Traditional Machine Learning  
**Duration:** 1.5 hours  
**Dataset:** T-ECD Retail Classroom  
**Environment:** Python 3.13, VS Code/Jupyter, scikit-learn

> Curriculum note: SVM is treated as Day 9 based on the sequence established in the conversation and the Traditional ML topic list. The detailed Blueprint V2 day-by-day allocation was not available for direct verification.

## 1. Day Overview & Objectives

This session introduces Support Vector Machines (SVM), a supervised learning algorithm that constructs decision boundaries to separate classes.

By the end of the session, students should be able to:
- Explain the maximum-margin idea behind SVM.
- Identify support vectors and understand their role.
- Explain the purpose of the `C` parameter.
- Distinguish linear and RBF-kernel SVM classifiers.
- Train and evaluate SVM models using scikit-learn.
- Explain why feature scaling is important for SVM.

**Prerequisites:** Classification fundamentals, train-test split, basic Decision Trees and ensemble classifiers, pandas, scikit-learn pipelines, and the T-ECD Retail Classroom dataset.

## 2. Conceptual Deep Dive

### 2.1 What is an SVM?

A Support Vector Machine is a supervised learning algorithm commonly used for classification. It attempts to find a decision boundary, called a hyperplane, that separates classes. In two dimensions, the hyperplane is a line; in higher-dimensional spaces, it is a plane or hyperplane.

### 2.2 Maximum margin

Several boundaries may separate two classes. SVM seeks a boundary with a large margin: the distance between the decision boundary and the nearest observations from each class. A large margin can help the model generalise to unseen observations.

### 2.3 Support vectors

Support vectors are the training observations closest to the decision boundary. They help determine the position and orientation of the margin and separating boundary.

### 2.4 The C parameter

`C` controls the trade-off between a wider margin and classification errors.
- **Smaller C:** permits more training errors in exchange for a wider, more regularised margin.
- **Larger C:** penalises training errors more strongly and may fit the training data more closely.

Neither setting is universally best. Compare values using a consistent validation setup.

### 2.5 Linear and nonlinear SVM

A linear SVM uses a linear decision boundary. When a linear boundary is insufficient, kernel functions allow SVM to represent nonlinear boundaries.

The notebook introduces the **Radial Basis Function (RBF) kernel**, which measures similarity based on distance in the transformed feature space.

`gamma` controls the influence range of individual training examples:
- Lower gamma produces broader, smoother influence.
- Higher gamma produces more local influence and can create more complex boundaries.

### 2.6 Why feature scaling matters

SVM relies on margins and, for kernel methods, distances. A feature with a much larger numerical scale can dominate these calculations. Standardising numeric variables helps put them on a comparable scale.

The notebook one-hot encodes categorical fields, standardises numeric time features and fits transformations inside the pipeline to avoid test-data leakage.

## 3. Practical Implementation & Code

### 3.1 Dataset and prediction task

The notebook uses T-ECD Retail Classroom and these documented fields:
- `timestamp`
- `user_id`
- `item_id`
- `subdomain`
- `action_type`
- `os`

The target is `action_type`. Predictors are `subdomain`, `os`, event hour and event day of week. Raw `user_id` and `item_id` identifiers are excluded.

**Task limitation:** The exercise predicts the recorded `action_type` from attributes of the same event record. It does not predict a customer's next action or establish customer intent or causation.

### 3.2 Why the sample is capped

Kernel-based SVM training can become computationally expensive as the number of observations grows. The notebook uses a reproducible sample of up to 5,000 rows so that linear and RBF demonstrations remain manageable on typical student computers. This sample is for classroom learning, not production conclusions.

### 3.3 Models used

- **Linear SVM:** scikit-learn `LinearSVC`, designed for efficient linear classification.
- **RBF SVM:** scikit-learn `SVC(kernel="rbf")`, which can represent nonlinear decision boundaries.

The notebook compares accuracy, macro F1 and weighted F1, then inspects the classification report and confusion matrix.

### 3.4 Evaluation metrics

- **Accuracy:** fraction of all predictions that are correct.
- **Macro F1:** mean of class-level F1 scores, giving each class equal weight.
- **Weighted F1:** class-level F1 averaged according to each class's support.

For imbalanced classes, accuracy alone can hide weak performance on less frequent classes. Review macro F1 and the confusion matrix as well.

### 3.5 Common pitfalls and best practices

| Pitfall | Better practice |
|---|---|
| Skipping scaling | Scale numeric features inside the pipeline |
| Fitting preprocessing before the split | Fit transformations on training data only |
| Running RBF SVM on a very large sample | Start with a manageable sample and monitor runtime |
| Assuming higher `C` is always better | Compare values using a consistent validation setup |
| Comparing models on different splits | Use the same train/test split |
| Reporting accuracy alone | Include macro F1 and class-level errors |
| Calling event classification next-action prediction | State the prediction task precisely |

## 4. Real-World Case Study

### E-commerce event classification

An e-commerce analytics team wants to classify recorded platform events using attributes available on each event. It compares a linear SVM with an RBF SVM to understand whether a more flexible decision boundary improves class separation.

The team reviews macro F1, weighted F1, accuracy and the confusion matrix. It also considers execution time and the cost of misclassifying particular event types.

This event-level exercise does not demonstrate future customer behaviour prediction.

## 5. Hands-On Exercise & Challenge

**Assignment title:** Compare Linear and RBF SVM classifiers.

Students should:
1. Run the notebook.
2. Record accuracy, macro F1 and weighted F1 for both models.
3. Compare Linear SVM with `C=0.1`, `C=1.0` and `C=10.0`.
4. Record training time where possible.
5. Review the confusion matrix.
6. Write a short business interpretation.

**Expected output**
- Model comparison table.
- Small `C` experiment table.
- Confusion matrix.
- Brief interpretation of class-level errors.
- Explanation of why feature scaling matters.

**Hint:** Keep the train/test split fixed, change one parameter at a time, and compare metrics as well as execution time.

## 6. Knowledge Check

1. **What is the main objective of an SVM classifier?**  
   To find a decision boundary that separates classes while seeking a large margin.

2. **What are support vectors?**  
   Training observations closest to the decision boundary that help define the margin and boundary.

3. **What does `C` control?**  
   The trade-off between margin width and penalties for classification errors.

4. **Why is feature scaling important for SVM?**  
   SVM uses margins and, for kernel methods, distances. Features on very different scales can dominate.

5. **When might an RBF kernel be useful?**  
   When a linear boundary may not adequately separate the classes and a nonlinear boundary is appropriate.

## Suggested 90-minute delivery

| Segment | Time | Focus |
|---|---:|---|
| Concepts | 18 min | Hyperplane, margin, support vectors, kernels |
| Instructor walkthrough | 37 min | Preprocessing, Linear SVM and RBF SVM |
| Hands-on modification | 20 min | Compare `C` values and kernels |
| Business interpretation | 15 min | Metrics, confusion matrix and limitations |

## Student deliverables
- Completed `Day_09_Support_Vector_Machines_Student_Practice.ipynb`
- SVM comparison table
- Confusion matrix
- Short business interpretation
