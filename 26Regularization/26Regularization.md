# Regularization

Regularization is an important technique in machine learning that helps to improve model accuracy by preventing overfitting which happens when a model learns the training data too well including noise and outliers and perform poor on new data. By adding a penalty for complexity it helps simpler models to perform better on new data.

We have studied in bias-variance tradeoff that to reduce overfitting and underfitting of model we have three techniques:

- Bagging
- Boosting
- Regularization

Here we will discuss regularization in detail.

**Note:**
*This is a technique that should be by default implemented in the model, because this techniques doesn't has any negative effect on the model, on the other hand it only improves the model's perfomance.*

Following are the types of regularization that we study here:

- Ridge (L2) Regularization
- Lass (L1) Regularization
- ElasticNet Regularization

## Ridge Regularization

Here we will discuss the ridge regularization in terms of linear regression.

!["Ridge Regression 01"](./ridge_regression_01.jpeg)
!["Ridge Regression 02"](./ridge_regression_02.jpeg)
!["Ridge Regression 03"](./ridge_regression_03.jpeg)
!["Ridge Regression 04"](./ridge_regression_04.jpeg)
!["Ridge Regression 05"](./ridge_regression_05.jpeg)

!["Ridge Regression GD 01"](./ridge_regression_gd_01.jpeg)
!["Ridge Regression GD 02"](./ridge_regression_gd_02.jpeg)

### Python Implementation

```python
from sklearn.linear_model import Ridge

# alpha is same as lambda
r = Ridge(alpha=0.0001)
r.fit(X_train, y_train)
```

## Key point for Ridge Regression

### How the coefficients get effected with increase in λ value?

The range of λ increase from `[0 ... ∞]`, so the increase in λ value decreases the coefficients value. The values converge towards zero but never reach zero.

### How will the coefficients value decrease when the λ value is increased, or what is relation between high coeff. values and lower coeff. values with λ?

The higher the coeff. value the more quickly it converges to zero, in comparison to coeff. value that is small.

!["Bias Variance Tradeoff Graph"](./bias_variance_tradeoff_graph.png)

**Now how will we know the best value of λ?**

We can see in the following graph the point at where both the lines are intersecting. We want such value of λ for which there is low bias and low variance.

!["Bias Variance Tradeoff Intersecting Point"](./bias_var_tradeoff_geo_intersect.png)

So, we will choose points for λ just before the intersecting point where the bias and variance both are small.

!["Bias Variance Tradeoff Best Points"](./bias_var_tradeoff_points.png)

### What is the effect of λ on loss function?

For simplicity, we will take the loss function of linear regression and also add the shrinkage coefficient, and take b as constant. So our loss function will depend on `m` only. So now we will plot a graph against loss function `L` and `m`, and see the effect of λ on `L` by changing value of λ.

!["Loss function Vs m graph"](./l_vs_m_graph.png)

The graph is between loss on y-axis and m on x-axis.

Here is the graph we can see that increase in shifts our graph minima towards zero. This the reason that increase in λ, make the coefficients value converge to zero (our loss function shift towards zero.)

### Why ridge regression is called "ridge" regression?

!["Ridge Regression Name Explanation"](./ridge_regression_name_explanation.jpeg)
!["Ridge Regression Graph"](./ridge_regression_graph.png)

**Ridge Regression should only be applied when the input columns are >=2.**

**Note:**
*The term `λ||w||^2` is also known as shrinkage coefficient.*

## Lasso Regression (L1 Regularization)

Lasso regression (Least Absolute Shrinkage and Selection Operator) is a machine learning technique that performs both regularization and feature selection by adding a penalty term based on the absolute values of coefficients to a linear regression model. This L1 penalty shrinks less important feature coefficients to exactly zero, effectively removing them from the model, which helps to prevent overfitting, handle high-dimensional data, and create more interpretable and simpler models.

**Formula**

!["Lasso Regression Formula"](./lasso_formula.png)

where `Σ|β|` is equal to `|β1| + |β2| + |β3| ... + |βn|`

Unlike Ridge Regression, Lasso Regression makes the coefficients zero for large value of λ.

Let's understand its importance with an example. Suppose we have data with huge number of features, so in these types of dataset the chance of model overfitting is very high. Here if we apply Ridge, nonw of the coeffiecients will become zero, but they converge to zero, but in the case of Lasso, with increase in value of λ, the feature with less importance will have their coefficients become zero. So inherently, feature selection takes place.

### Effect on higher coefficients

Higher coefficients are effected more in Lasso (they become zero quickly).

### Bias-Variance Tradeoff in Lass

The bias-variance tradeoff refers to the balance between two types of errors in a model:

- Bias: Error caused by over simplistic assumptions of the data.
- Variance: Error caused by the model being too sensitive to small changes in the training data.

When implementing Lasso Regression the L1 regularization penalty reduces variance by making the coefficients of less important features to zero. This prevents overfitting by ensuring model doesn't fit to noise in the data.

However increasing regularization strength i.e raising the lambda value can increase bias. This happens because a stronger penalty can cause the model to oversimplify making it unable to capture the true relationships in the data leading to underfitting.

Thus the goal is to choose right lambda value that balances both bias and variance through cross-validation.

### Effect of Lasso on loss function

- The L1 penalty increases the loss when coefficients become large.
- Model is encouraged to keep coefficients small.
- Larger λ: stronger penalty → simpler model, higher bias, lower variance.
- Smaller λ: weaker penalty → model closer to OLS, lower bias, higher variance.
- Because of the absolute value, the optimization creates sharp corners at zero.
- That’s why coefficients can hit exactly zero (sparse solution).

**NOTE:**
*We will use ridge regression in those cases when we know that all features are important, whereas lasso regression in used when we know that a subset of features is important, not all the features.*

## ElasticNet Regression

Elastic Net is a regularized linear regression method that combines the penalties of Lasso (L1 regularization) and Ridge (L2 regularization) into a single model. This hybrid approach offers a powerful and flexible solution for addressing the challenges of overfitting and multicollinearity in datasets with a large number of features. 

**Use when we don't know before-hand that which feature is important and which is not, also it is applied when there is multi-collinearity in input columns.**

**Formula**

!["ElasticNet Formula"](./elasticnet_formula.png)

Where

!["ElasticNet Formula 02"](./elasticnet_formula02.png)
!["ElasticNet Formula 03"](./elasticnet_formula03.png)

In scikit-learn if l1_ratio is increased, for example to `0.9` then it means apply `90%` ridge and `10%` lasso.