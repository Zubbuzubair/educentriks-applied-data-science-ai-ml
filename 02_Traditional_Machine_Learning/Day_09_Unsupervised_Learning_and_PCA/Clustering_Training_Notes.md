# Day 10: Clustering – Customer Behaviour Segmentation

**Programme:** Applied Data Science, AI/ML & Generative AI  
**Technology:** Python 3.13.x, VS Code, Jupyter Notebook, pandas, NumPy, Matplotlib, scikit-learn  
**Dataset:** T-ECD Retail Classroom subset  
**Session duration:** 90 minutes

---

## 1. Day Overview & Objectives

### Core learning objectives

By the end of this session, learners should be able to:

1. Explain unsupervised learning and how clustering differs from classification.
2. Convert event-level retail records into user-level behavioural features.
3. Explain the role of scaling in distance-based algorithms.
4. Implement K-Means and evaluate candidate cluster counts using inertia and silhouette score.
5. Profile clusters and communicate business implications without overstating what the data proves.

### Prerequisites

- Python, pandas and basic visualisation.
- Basic understanding of classification from earlier sessions.
- T-ECD Retail Classroom dataset downloaded and extracted.
- Project `.venv` configured with the approved Python 3.13 environment.

### Session positioning

Day 10 introduces an unsupervised learning problem. Unlike classification, there is no known target column for the model to predict. The objective is to discover groups of users with similar observed behaviour.

---

## 2. Conceptual Deep Dive

### 2.1 What is clustering?

Clustering is an unsupervised machine learning technique that groups observations based on similarity. The algorithm receives feature values but no pre-existing class labels.

A retail organisation may have millions of browsing and transaction events. Rather than manually defining every customer category, an analyst can construct behavioural profiles and explore whether groups emerge naturally.

| Classification | Clustering |
|---|---|
| Supervised learning | Unsupervised learning |
| Uses a known target label | No target label is supplied |
| Learns to predict a class | Finds groups based on similarity |
| Evaluated against known labels | Evaluated using internal measures and business interpretation |

A cluster ID is not a prediction of a customer's future action. It is a group assignment based on the features supplied to the algorithm.

### 2.2 Unit of analysis: event vs user

The T-ECD source is event-level data. One user may generate many records. If the business question is customer segmentation, the model should generally receive one row per user.

For this exercise, events are aggregated to user-level measures:

- total recorded events;
- number of distinct items interacted with;
- number of distinct subdomains visited;
- number of distinct active dates;
- counts of each observed action type;
- counts of each observed operating-system value.

The resulting row represents observed activity in the available data window. It does not represent complete lifetime behaviour.

### 2.3 K-Means clustering

K-Means aims to partition observations into \(k\) clusters. Each cluster is represented by a centroid: the mean feature vector of the observations assigned to it.

The algorithm repeatedly:
1. Initialises \(k\) centroids.
2. Assigns each observation to its nearest centroid.
3. Recalculates each centroid as the mean of its assigned observations.
4. Repeats until the solution stabilises or the iteration limit is reached.

Its objective is to minimise within-cluster sum of squared distances:

\[
\text{Inertia} = \sum_{j=1}^{k}\sum_{x_i \in C_j}\|x_i-\mu_j\|^2
\]

where \(C_j\) is a cluster and \(\mu_j\) is its centroid.

**Business analogy:** Imagine placing service locations to minimise the distance customers travel. K-Means repeatedly adjusts the locations and customer assignments to reduce total distance. In segmentation, centroids are positions in feature space, not physical locations.

### 2.4 Why scaling matters

K-Means uses distance calculations. If one feature ranges from 1 to 100,000 and another from 1 to 5, the large-range feature can dominate the distance calculation.

Standardisation transforms each feature approximately to:

\[
z = \frac{x-\mu}{\sigma}
\]

where \(\mu\) is the feature mean and \(\sigma\) is its standard deviation.

This puts features on comparable scales. It does not mean every feature is equally important to the business; feature selection and validation still matter.

### 2.5 Selecting the number of clusters

There is no universally correct value of \(k\).

**Inertia / elbow method**
- Inertia measures within-cluster squared distances.
- It decreases as more clusters are added.
- Plot inertia for candidate values of \(k\).
- Look for a point where additional clusters produce diminishing reductions.
- The elbow can be subjective and should not be used alone.

**Silhouette score**
- Compares how close an observation is to its own cluster against other clusters.
- Values are generally between -1 and 1.
- A higher score generally indicates better separation.
- A high score does not automatically mean the clusters are commercially useful.

For large datasets, silhouette calculations can be expensive. The notebook uses a reproducible sample.

### 2.6 Interpreting cluster profiles

The numeric labels assigned by K-Means (0, 1, 2, and so on) are arbitrary. Cluster 0 is not inherently better than Cluster 1.

After fitting the model:
- inspect cluster sizes;
- compare average feature values;
- identify features that distinguish each group;
- consider whether the groups are stable and operationally meaningful;
- describe clusters using evidence, not assumptions.

Do not call a group “high-value”, “loyal”, “likely to buy” or “at risk” unless those concepts are supported by separately defined and validated business outcomes.

---

## 3. Practical Implementation & Code

### 3.1 Dataset and documented schema

The exercise uses the approved T-ECD Retail Classroom subset. The documented fields are:

| Column | Role in this exercise |
|---|---|
| `timestamp` | Derive activity date |
| `user_id` | Entity identifier for aggregation; excluded from model features |
| `item_id` | Count distinct items interacted with |
| `subdomain` | Count distinct subdomains visited |
| `action_type` | Build per-user action counts |
| `os` | Build per-user operating-system counts |

Do not assume specific action categories or undocumented meanings. The notebook inspects the values present in the loaded sample and pivots them dynamically.

### 3.2 Data loading and preparation

The student notebook:
1. Locates Parquet files under `data/T-ECD_Retail-Classroom`.
2. Reads only the six documented columns.
3. Uses a deterministic event-row cap for classroom responsiveness.
4. Parses timestamps and removes rows missing required aggregation fields.

If the local folder name differs, update `DATA_DIR`. Do not change the source schema to match an assumed version.

### 3.3 User-level feature engineering

The notebook creates a user-level feature table with:
- `total_events`;
- `distinct_items`;
- `distinct_subdomains`;
- `active_dates`;
- dynamic counts for each observed `action_type`;
- dynamic counts for each observed `os` value.

Identifiers remain in the index for traceability and are not passed into K-Means.

### 3.4 Scaling and fitting

The notebook uses:
- `StandardScaler` for feature standardisation;
- `KMeans` from scikit-learn;
- a fixed random seed for reproducibility;
- `n_init=10` for multiple centroid initialisations.

The first demonstration uses `k=3` as a teaching baseline. Learners should compare alternative values rather than assume three clusters is optimal.

### 3.5 Evaluation and profiling

The notebook calculates:
- inertia for candidate values of \(k\);
- silhouette score on a deterministic subset;
- cluster sizes and percentage share;
- average behavioural features per cluster.

The profile table is the bridge between algorithm output and business interpretation.

### 3.6 Common pitfalls and best practices

| Pitfall | Why it matters | Better practice |
|---|---|---|
| Passing `user_id` into K-Means | Encoded identifiers have no meaningful numeric distance | Keep identifiers as an index only |
| Clustering raw event rows for customer segmentation | Users with many events dominate the dataset | Aggregate to one row per user |
| Skipping scaling | Large-range features can dominate distance | Standardise numeric features |
| Choosing the largest `k` because inertia is lowest | Inertia falls as `k` increases | Compare elbow, silhouette, sizes and usefulness |
| Treating cluster numbers as ranks | Cluster labels are arbitrary | Profile each cluster |
| Claiming clusters predict purchases | No purchase target is supplied in this exercise | Validate hypotheses with downstream outcomes or experiments |
| Ignoring the sampling window | Observed activity may not represent lifetime behaviour | State the data window and sampling limitations |

---

## 4. Real-World Case Study: Retail Behaviour Segmentation

### Business situation

A retail organisation wants to improve product discovery and customer engagement. Its event platform records browsing and transaction-related interactions. The analytics team wants to explore whether users display different patterns of observed activity.

### Analytical approach

1. Aggregate event records to user-level profiles.
2. Create behavioural features such as event volume, item breadth and action counts.
3. Standardise the features.
4. Fit K-Means models for a small range of candidate cluster counts.
5. Compare inertia, silhouette scores and cluster sizes.
6. Profile clusters and formulate testable business hypotheses.

### Possible business hypotheses

- Users with broad item exploration may respond to improved product discovery.
- Users with narrow exploration may benefit from more relevant category navigation.
- Users with low observed activity may require more evidence before an intervention is designed.

These are hypotheses, not established facts. The organisation should run controlled experiments and measure outcomes before operationalising a strategy.

### Business measures to validate later

Depending on the organisation's definitions and available data, follow-up validation might examine conversion rate, revenue per user, repeat activity or campaign response. Those outcomes are not supplied by the clustering features in this exercise.

---

## 5. Hands-On Exercise & Challenge

### Assignment: Compare and recommend a retail segmentation model

Run the notebook with at least three candidate values of \(k\), such as 2, 3 and 4.

### Expected output

Submit:
1. A comparison table containing \(k\), inertia and silhouette score.
2. A cluster-size table with user counts and percentage shares.
3. A cluster profile table.
4. A short evidence-based description of each cluster.
5. One proposed business experiment and the metric that would validate it.

### Guidance

- Compare the cluster-size distribution. Very small clusters may be difficult to action.
- Identify the features that most clearly distinguish each cluster.
- Do not interpret cluster IDs as a ranking.
- Explain how the event sampling cap and observation window may affect the result.
- State what additional outcome data would be needed to validate a commercial claim.

---

## 6. Knowledge Check

### Questions

1. Why do we aggregate event records to user-level rows for this exercise?
2. Why is standardisation important for K-Means?
3. What does inertia measure, and why should it not be used alone to select \(k\)?
4. What does a higher silhouette score generally indicate?
5. Why should a cluster not automatically be called a “high-value customer” segment?

### Suggested answers

1. The business entity being segmented is the user. Aggregation creates one behavioural feature vector per user.
2. K-Means is distance-based. Scaling reduces the risk that large-range features dominate distance calculations.
3. Inertia measures within-cluster squared distances. It decreases as \(k\) increases, so the lowest value is not automatically the best model.
4. It generally indicates that observations are closer to their own cluster than to neighbouring clusters.
5. The exercise uses observed event behaviour, not validated revenue, profitability, loyalty or future purchase outcomes.

---

## Instructor delivery reminder

Keep the session focused on the clustering workflow rather than broad re-teaching of pandas or exploratory data analysis. Emphasise the unit of analysis, feature design, scaling, model evaluation and responsible interpretation. Students should complete the candidate-\(k\) comparisons and written interpretation themselves.
