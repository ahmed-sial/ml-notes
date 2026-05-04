# Bagging

Bagging is made up of two words, **B**ootstrapping and **Agg**regation. So in bagging there will be two steps:

- Bootstrapping:
    - According to statistics, bootstrapping is a technique where we draw sample at random from given population.
- Aggregation

## Core Idea

Let's understand the main idea with an example.

Suppose we have a classification dataset having `10000` samples. Now we take a specific number of models (it can be 2, 3 or 100). Here we have to make sure that all the models are based on same algorithms. Now we will train each of model by giving random subset of original data to each of the model, so each model will be trained on seperate data. Suppose we have decided to give `1000` samples to each model, so here we will do bootstrapping, either with replacement or without replacement. So when we train our model on subset of our original data, it is called acutally **bootstrapping**. Now suppose we have got a query point, so that point is given to each model and prediction is done. Here again the majority count rule is applied to make final prediction. So the step where we take the majority count from all model output and decide final output is called **aggregation**.

## How bagging works?

The whole game is bias-variance tradeoff. The main idea is to achieve low-bias and low-variance. Most of the machine learning algorithms will be either "low-bias; high-variance" or "high-bias; low-variance". The ideal combination of "low-bias; low-variance" is not achieved, but with bagging we can achieve it. Now the question is how to achieve this?

While doing bagging, we take "low-bias; high-variance" algorithms and make them our base models (e.g. decision trees with `max_depth=None`). So these models will give `100%` accuracy on training data because of overfitting, so this is case of "low-bias; high-variance". Now to increase the efficiency of these models we will only tune the variance, not biasness because we have achieved the goal of low-biasness.

Now how does bagging reduces variance?

We create subsets of data to train model, so suppose we change the data somehow, for example, we change 100 sample from our 10000 samples dataset. Now if the model was just one decision tree or any model, the whole logic of model would have changed because of those 100 new samples, but in case of bagging this would not happen. The whole new 100 samples will not be given to any one model, rather than bootstrapping is done and only a portion of those 100 samples or none is given to each model, which will not make any difference in any model, so we have also achieved variance. So the impact of 100 samples is distributed among all the models so variance is reduced of whole ensemble model. So we will get consistent results.

**Note:** Bagging is not restricted to only decision trees, we can apply bagging to any algorithm.

## Types of Bagging

The types of bagging are based on how we create subsets of the original data. Up until now we have discussed row sampling with replacement.

**Note:** In replacement, you randomly pick rows for training, but every time you pick a row, you put it back into the dataset, so it can be picked again.

### Vanilla Bagging (Bootstraping)

- Row sampling with replacement.

```python
df.sample(n, replace=True)
```

### Pasting

- Row sampling but without replacement.

```python
df.sample(n, replace=False)
```

### Random Subspaces

- Column sampling with or without replacement.

```python
df.sample(n, replace=True, axis=1)
```

### Random Patches

- Row sampling along with column sampling.

```python
df.sample(n, replace=True).sample(m, replace=True, axis=1)
```

**Note:** `replace=True` → enables sampling with replacement:

- After selecting a row, it goes back into the pool.
- The same row can be chosen again.
- Some rows may not be chosen at all.

## Python Implementation

### BaggingClassifier

```python
# Simple Bagging
bag = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=500,
    max_samples=0.25,
    bootstrap=True,
    random_state=42
)

# Pasting
bag = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=500,
    boostrap=False, # sampling without replacement
    max_samples=0.25,
    bootstrap=True,
    random_state=42
)

# Random Subspace s
bag = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=500,
    max_samples=1.0, # take all samples
    boostrap=False, # sampling without replacement
    max_features=0.5,
    bootstrap_features=True,
    random_state=42
)
# Random Patches
bag = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=500,
    max_samples=0.25,
    bootstrap=True,
    max_features=0.5,
    bootstrap_features=True,
    random_state=42
)
```

### BaggingRegressor

```python
bag_regressor = BaggingRegressor(random_state=1)
bag_regressor.fit(X_train, Y_train)
```

### OOB (Out-of-Bag) Score

When we use bagging (bootstrap aggregating), each base learner is trained on a bootstrap sample of the dataset, created by row sampling with replacement (`replace=True`).

- Each bootstrap sample contains about 63% unique rows from the original dataset.
- The remaining ~37% of rows are left out — these are called the Out-of-Bag (OOB) samples.

The OOB score is the model’s accuracy (or error) measured on these left-out OOB samples, instead of using a separate validation/test set.

```python
# OOB Score
bag = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=500,
    boostrap=False, # sampling without replacement
    max_samples=0.25,
    bootstrap=True,
    oob_score=True,
    random_state=42
)
print(bag.oob_score_)
```


## Bagging Tips

- Bagging generally gives better results that pasting
- Good results come around 25% to 50% of row sampling mark, `max_samples=0.25`.
- Random patches and subspaces should be used while dealing with high dimensional data.
- To find correct hyperparameter values we can do GridSearchCV/RandomSearchCV.