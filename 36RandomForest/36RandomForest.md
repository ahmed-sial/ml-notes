# Random Forest

Random Forest is an ensemble machine learning algorithm that constructs multiple decision trees during training and outputs the mode of the classes (for classification) or mean prediction (for regression) of the individual trees. It belongs to the family of bagging (bootstrap aggregating) algorithms.

Random Forest is an algorithm that doesn't require much tuning, and without much tuning the result are extraordinary.

Random Forest comes from two words:

- **Random**: it's a bagging technique where we pick random samples or features for training our model.
- **Forest**: collection of multiple decision trees.

## How RF works so well?

If we give low-bias; high-variance algorithm to it, it converts that to low-bias; low-variance.

The remaing working is same as the Bagging working with bias-variance tradeoff (as discussed in previous lecture).

## Python Implementation

### RandomForestClassifier

```python
rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(X_train, y_train)
```

### RandomForestRegressor

```python
rf = RandomForestRegressor(n_estimators=500, random_state=42)
rf.fit(X_train, y_train)
```

## Difference b/w Bagging and Random Forest

- The first difference is that in we can use any base model in bagging, but in random forest only decision tree is used. So bagging is general technique, whereas random forest is specialized case of bagging where only decision tree is used.


## Feature Importance using Tree based Algorithms