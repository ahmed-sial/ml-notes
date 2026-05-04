# Regression Metrcis

Regression metrics are quantitative measures used to assess how accurately a regression model predicts continuous outcomes by comparing its predictions to actual values. Our main goal is to reduce these error metrics for our model.

## Mean Absolute Error

MAE measures the average of the absolute differences between actual and predicted values. It provides a clear picture of the average magnitude of errors in the predictions, irrespective of their direction.

**Geometric Interpretation**

!["MAE Geometrically"](./mae_geo.png)


**Formula**

!["MAE Formula"](./mean_absolute_error.png)

### Advantages

- After solving this formula, we get a scalar value which is actually loss, and the main goal is to reduce the mean absolute error. The advantage of MAE is that the scalar we get is exactly in terms of target column or `y-axis`. So unit of MAE and output column is same. For example, if we have `cgpa` and `package (in lpa)`, so if the MAE is `1.5` then it means that the error or loss is of `1.5 lpa`.

- Robust to outliers. It is effect to outliers but relatively less to Mean Squared Error.

### Disadvantages

- MAE is not differentiable at zero, which can complicate optimization algorithms that rely on derivatives.

- MAE treats all prediction errors equally, regardless of their magnitude. This can be a drawback when different errors should be weighted differently based on their importance.

## Mean Squared Error

MSE computes the average of the squared differences between actual and predicted values. It emphasizes larger errors due to the squaring process, making it particularly sensitive to outliers.

In our previous lecture of simple linear regression, we actually use this mean square error as our loss function and tries to minimize it.

**Geometrically**

!["MSE Geometrically"](./mse_geo.png)

So the MSE combine all the squares' area and tries to minimize the area.

**Formula**

!["MSE Formula"](./mse_formula.png)

### Advantages

- The main advantage for it is that we can use it as loss function because it is differentiable at every point.

- MSE squares the errors, giving more weight to larger errors. This property makes it suitable for applications where larger errors are of particular concern.

### Disadvantages

- Unlike MAE, the unit of output column and scalar value calculated from MSE are not same. For example, if unit of output column is `y-lpa` then unit of MSE will be `(y-lpa)^2`. SO interpretation is tricky.

- Very sensitive to outliers.

## Root Mean Squared Error

RMSE is the square root of MSE and shares its sensitivity to larger errors. However, its interpretation aligns more closely with the scale of the target variable, making it easier to comprehend.

**Formula**

!["RMSE Formula"](./rmse_formula.png)

### Advantages

- Unlike MSE, RMSE shares the same scale as the dependent variable, making it easier to interpret in practical terms.

- RMSE penalizes larger errors more heavily than MAE, providing a more comprehensive evaluation of model performance.

### Disadvantages

- Like MSE, RMSE is sensitive to outliers due to the squaring of errors, potentially skewing the assessment of model accuracy.

- While RMSE offers a more intuitive interpretation than MSE, it may still pose challenges in conveying results to non-technical audiences.

**NOTE:**
*MSE, RMSE, MAE metrics depends on context. If it is 1.5 in terms of LPA then it would be fine. But if 1.5 is in terms of starring wheel angle, then it is not find because that could cause accident.*

## R2 Score (a.k.a coefficent of determination + goodness of fit)

Let's understand this with an example.

We have `cgpa` and `package` dataset. Now suppose we don't have `cgpa` column and only have `package` column in our dataset. So now if we ask a question from a university staff that what would be `package` for a student, they might give us the mean of all past packages. So if our data is like the below diagram, then in worst case scenerio, the best option would be the mean of data as shown here.

!["R2 Mean Geometrically"](./r2_mean_geo.png)

Now we have input column and we will take help from it in calculating R2 score.

So, we will draw the regression line of our model. This regression line is the best-fit line and is our model actual prediction.

!["Mean Vs Best-fit Geometrically"](./mean_and_bestfit_line_geo.png)

Now what R2 score does it that it compare linear regression line (best-fit line) with mean line and compare that how much the best-fit line is better than mean line.

`r2 = 1 - (SSr / SSm)`

where `SSr` is the sum of squared error in regression line and `SSm` is the sum of squared error in the mean line.

So main idea is *hamare worst ke comparison me hamara best kitna acha ha*.

**Interpretation of R2 Score**

- `r2 = 0`
    - If r2 is equal to zero then it means that the term `(SSr / SSm)` is equal to `1`, which means that the error that regression line is making is same as the error made by mean line, which means that regression line overlaps mean line, so the `cgpa` column has no effect, because at the end we are giving result by calculating mean.

- `r2 = 1`
    - If r2 is equal to one then it means that the term `(SSr / SSm)` is equal to `0`, and the qoutient term can only be zero when `SSr` is zero, which means that our regression line is not making any error and is passing from all points (which is not possible).

- `r2 < 0`
    - If r2 is negative then it means that the term `(SSr / SSm)` is greater than `1`, and the qoutient can only be greater than one if `SSr > SSm`, which means that our regression line is making more mistake even from our mean line, which is worst case scenerio.

- Another important interpretation of `r2 score` is also in terms of variance. Let's understand this with an example. Suppose the `r2 score` is `0.80` for our dataset consisting of `cgpa` and `package` columns. This interpretation means that the input column `cgpa` is able to explain `80%` of variance in LPA, and we don't know about the other `20%`. Also if there are two input columns like `cgpa` and `iq`, then it means that both input column are able to explain the `80%` of variance in LPA (output column), still we don't know about the other `20%`, it can be anything like natural cause.

So the more we move to perfection, the more `r2 score` and vice versa.

**NOTE:**
*Unlike other metrics R2 score is independent of context. It doesn't depends on datasets.*

**Problem with R2 score**

Again let's take the previous example of placement dataset. If we add more columns in our dataset the r2 score increases. If we add relevant columns then there is no issue, but if an irrelevant column is added like `temperature`, even then the r2 score can increase or remains same, but it should decrease, because `temperature` doesn't has any effect. Here the increase or remaining same, both are not accepatble. So to solve this there comes *Adjusted r2 score*.

## Adjusted R2 Score

**Formula**

`r2(adjusted) = 1 - [(1 - r2) * (n - 1) / (n - 1 - k)]`

Where `n` is number of rows and `k` is total number of input columns.

This formula is designed in such a way that is eliminates the flaw of r2 score.

Using adjusted r2 score is good idea when we are dealing with scenrios where there are plenty of input columns or when using multiple linear regression.

By rule, we should find both r2 and adjusted r2 for our model. If there is huge difference between both then we can conclude that r2 is causing problem and adjusted r2 is more reliable.

## Python Implementation

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test)

# Mean absolute error
print("MAE", mean_absolute_error(y_test, y_pred))

# Mean squared error
print("MSE", mean_squared_error(y_test, y_pred))

# Root mean squared error
print("RMSE", np.sqrt(mean_squared_error(y_test, y_pred)))

# R2 score
print("R2", r2_score(y_test, y_pred))

# Adusted R2 score
print("Adjusted R2", (1 - (1 - r2_score(y_test, y_pred) * (X_test.shape[0] - 1)) / (X_test.shape[0] - 1 - X_test.shape[1])))
```