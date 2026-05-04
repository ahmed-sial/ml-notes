# Voting Ensemble

A voting ensemble is a machine learning technique that combines the predictions of multiple standalone models to improve overall performance and accuracy. It works by training several independent models, often of different types, and then aggregating their predictions using either hard voting (a majority vote on class labels) or soft voting (a weighted average of predicted probabilities) for classification tasks. In regression tasks, the models' predictions are simply averaged.

## Why voting works?

- First assumption behind voting ensemble is that are base models should be independent in nature. If the base models are similar, then voting doesn't work well.
- Second assumption is that accuracy of each base model should be greater than `50%`.

!["Voting Ensemble"](./voting_ensemble_01.png)

Now our voting classifier needs those cases where minimum two classifiers are speaking correctly, so in this case there are 4 of them, i.e. 1, 2, 3, 5. Now by combining all the accuracies together we can get:

$$
34.3 + 14.7 + 14.7 + 14.7 = 78.4
$$

So we have proven that accuracy of ensemble is greater than each of the individual base models.

## Hard Voting vs Soft Voting

### 1. Hard Voting (Majority Voting)

#### Definition

Each base classifier makes a prediction (a class label). The final prediction is the class that receives the **majority of votes** from the classifiers.

#### How It Works
Consider an example with 3 classifiers (`C1`, `C2`, `C3`):

- For an instance `x`, their predictions are:
  - `C1 → Class A`
  - `C2 → Class B` 
  - `C3 → Class A`
- Vote count: `Class A = 2`, `Class B = 1`
- **Final prediction = Class A**

#### Mathematical Expression

If there are `m` classifiers and the prediction of classifier `j` is ŷⱼ, then the ensemble prediction is:

$$
\hat y = mode(\hat y_1, \hat y_2 \dots \hat y_m)
$$

#### Characteristics

- Does **not require probability/confidence** estimates, only final class labels
- Works with classifiers that don't support probability estimates
- Robust when base models are **diverse**

#### Disadvantages

- Ignores the "confidence" of each classifier
- Example limitation: If two classifiers predict Class A with low probability (e.g., 0.51), but one predicts Class B with high confidence (e.g., 0.99), hard voting still chooses Class A

### 2. Soft Voting (Weighted Average Probability Voting)

#### Definition

Each classifier outputs a **class probability distribution** (instead of just a label). The probabilities are averaged (optionally weighted), and the class with the **highest average probability** is chosen.

#### How It Works

Consider 3 classifiers outputting probabilities for Class A and Class B:

- `C1: [0.9, 0.1]`
- `C2: [0.6, 0.4]`
- `C3: [0.3, 0.7]`

Average probability calculation:

```
[(0.9+0.6+0.3)/3, (0.1+0.4+0.7)/3] = [0.6, 0.4]
```

**Final prediction = Class A** (highest average probability)

#### Mathematical Expression

If pⱼ(c) is the probability given by classifier `j` for class `c`, then:

$$
\hat y = argmax_c (\frac{1}{m} \times \sum_{i = 1}^{m} p_i(c))
$$

#### Characteristics

- Uses **confidence** (probabilities) of classifiers
- More flexible and usually performs better than hard voting
- Allows **weighting classifiers** (e.g., give more importance to better models)

#### Disadvantages

- Requires classifiers that can produce probability estimates (`predict_proba`)
- Sensitive to poorly calibrated probabilities

### Comparison Table

| Aspect | Hard Voting (Majority) | Soft Voting (Average Probabilities) |
|--------|------------------------|-------------------------------------|
| **Input from models** | Class labels only | Class probabilities |
| **Decision rule** | Majority vote (mode) | Argmax of averaged probabilities |
| **Confidence used?** | ❌ No | ✅ Yes |
| **Requires `predict_proba`** | ❌ No | ✅ Yes |
| **Flexibility** | Less flexible | More flexible |
| **Typical performance** | Good | Usually better than hard voting |
| **Weighted option** | ❌ Rare (except vote counts) | ✅ Can assign weights to classifiers |

### When to Use Each Method?

#### Use Hard Voting When:
- Classifiers don't provide probability estimates
- You only trust the **final label**, not probability calibration
- Working with diverse models that may have different probability scales

#### Use Soft Voting When:
- Classifiers can output reliable probabilities (`predict_proba`)
- You want to leverage the **confidence** of classifiers
- Seeking optimal performance (generally recommended for higher accuracy)

### Quick Intuition

**Hard Voting** is like an election where each person casts one vote, regardless of how strongly they feel about their choice.

**Soft Voting** is like an election where voters also indicate their confidence level, allowing strong opinions to carry more weight in the final decision.

## Python Implementation

### VotingClassifier

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbours import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selecton import cross_val_score

clf1 = LogisticRegression()
clf2 = KNeighborsClassifier()
clf1 = RandomForestClassifier()

estimators = [("lr", clf1), ("knn", clf2), ("rf", clf3)]

# Hard Voting
vc = VotingClassifier(estimator=estimator)
x = cross_val_score(vc, X, y, cv=10, scoring="accuracy")
print(np.round(np.mean(x), 2))

# Soft Voting
vc = VotingClassifier(estimator=estimator, voting="soft")
x = cross_val_score(vc, X, y, cv=10, scoring="accuracy")
print(np.round(np.mean(x), 2))

# Applying weight for each model is soft voting
for i in range(1, 4):
    for j in range(1, 4):
        for k in range(1, 4):
            vc = VotingClassifier(estimators=estimators, voting="soft", weights=[i, j, k])
            x = cross_val_score(vc, X, y, cv=10, scoring="accuracy")
            print("for i={}, j={}, k={}", format(i, j, k), np.round(np.mean(x), 2))
```

Another approach is to run same model with different hyperparamters, and then give those to ensemble to achieve even better accuracy than all those.

```python
from sklearn.svm import SVC
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, n_redundant=5, random_state=2)

svm1 = SVC(probability=True, kernel='poly', degree=1)
svm2 = SVC(probability=True, kernel='poly', degree=2)
svm3 = SVC(probability=True, kernel='poly', degree=3)
svm4 = SVC(probability=True, kernel='poly', degree=4)
svm5 = SVC(probability=True, kernel='poly', degree=5)

estimators = [('svm1',svm1),('svm2',svm2),('svm3',svm3),('svm4',svm4),('svm5',svm5)]

vc1 = VotingClassifier(estimators=estimators,voting='soft')
x = cross_val_score(vc1,X,y,cv=10,scoring='accuracy')
print(np.round(np.mean(x),2))
```

### VotingRegressor

```python
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import VotingRegressor

lr = LinearRegression()
dt = DecisionTreeRegressor()
svr = SVR()

estimators = [('lr',lr),('dt',dt),('svr',svr)]

vr = VotingRegressor(estimators)
scores = cross_val_score(vr,X,y,scoring='r2',cv=10)
print("Voting Regressor",np.round(np.mean(scores),2))

for i in range(1,4):
  for j in range(1,4):
    for k in range(1,4):
      vr = VotingRegressor(estimators,weights=[i,j,k])
      scores = cross_val_score(vr,X,y,scoring='r2',cv=10)
      print("For i={},j={},k={}".format(i,j,k),np.round(np.mean(scores),2))
```

Another approach is to run same model with different hyperparamters, and then give those to ensemble to achieve even better accuracy than all those.

```python
dt1 = DecisionTreeRegressor(max_depth=1)
dt2 = DecisionTreeRegressor(max_depth=3)
dt3 = DecisionTreeRegressor(max_depth=5)
dt4 = DecisionTreeRegressor(max_depth=7)
dt5 = DecisionTreeRegressor(max_depth=None)

estimators = [('dt1',dt1),('dt2',dt2),('dt3',dt3),('dt4',dt4),('dt5',dt5)]
     
vr = VotingRegressor(estimators)
scores = cross_val_score(vr,X,y,scoring='r2',cv=10)
print("Voting Regressor",np.round(np.mean(scores),2))
```