# Multiple Linear Regression

Multiple linear regression is a statistical method that models the relationship between a single continuous dependent variable and two or more independent (or explanatory) variables. It extends simple linear regression by allowing you to assess the simultaneous influence of several factors on a response, enabling you to predict the dependent variable's outcome and understand the separate effect of each independent variable while controlling for others.

Suppose we have a dataset consisting of `cgpa`, `iq` and `lpa`. Now in the case of simple linear regression, we had only one input column so we drew a regression line (best-fit line) that predicts for new data, but here we have two input columns and one output column, so in this case a *plane* will be plotted for the model's prediction.

So, in `3-D` a plane is drawn that passes closely from all points.

If we are in `4-D` onwards upto `n-D` then a hyperplane is used to make the prediction and again it passes closely from all points.

The general formula for multiple linear regression is as:

$$
y = B_0 + B_1x_1 + B_2x_2, \text{ for 3-D}
$$

or

$$
y = B_0 + B_1x_1 + B_2x_2 \dots B_nx_n, \text{ for n-D}
$$

## Humanly Interpretation

Again, suppose we have two input column `cgpa`, `iq` and one input column `package`. So according to equation of multiple linear regression:

`y = B0 + B1.x1 + B2.x2`

This will become:

`lpa = B0 + B1.cgpa + B2.iq`

Here the `B2` is telling us that to calculate `lpa` how much role is `iq` playing and same for `B1`. Here `B1..Bn` are weights for input columns, and `B0` is called offset.

So at the end main goal of multiple linear regression is to find the equation of hyperplane that passes closely from all the points.


## How to find equation of hyperplane?

# Pending********

## Python Implementation (only 3D)
```python
# Import necessary libs
from sklearn.datasets import make_regression
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Generate a random regression problem
X,y = make_regression(n_samples=100, n_features=2, n_informative=2, n_targets=1, noise=50)

# Convert to dataframe to make visually appealing
df = pd.DataFrame({'feature1':X[:,0],'feature2':X[:,1],'target':y})

# Plot a 3D plot
fig = px.scatter_3d(df, x='feature1', y='feature2', z='target')
fig.show()

# Train the model
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=3)
lr = LinearRegression()
lr.fit(X_train,y_train)
y_pred = lr.predict(X_test)
     
# Calculate metrics
print("MAE",mean_absolute_error(y_test,y_pred))
print("MSE",mean_squared_error(y_test,y_pred))
print("R2 score",r2_score(y_test,y_pred)) 

# Plot a 3D graph with regression plane
x = np.linspace(-5, 5, 10)
y = np.linspace(-5, 5, 10)
xGrid, yGrid = np.meshgrid(y, x)
z_final = lr.predict(final).reshape(10,10)
z = z_final
final = np.vstack((xGrid.ravel().reshape(1,100),yGrid.ravel().reshape(1,100))).T
fig = px.scatter_3d(df, x='feature1', y='feature2', z='target')
fig.add_trace(go.Surface(x = x, y = y, z =z ))
fig.show()
```

To get the coefficents we can write this, and it will give all the `B`s

```python
lr.coef_
```

To get the intercept:

```python
lr.intercept_
```

## Mathematical Formulation

!["Mathemtical Formulation 1"](./math_formulation_1.jpeg)
!["Mathemtical Formulation 2"](./math_formulation_2.jpeg)
!["Mathemtical Formulation 3"](./math_formulation_3.jpeg)
!["Mathemtical Formulation 4"](./math_formulation_4.jpeg)
!["Mathemtical Formulation 5"](./math_formulation_5.jpeg)
!["Mathemtical Formulation 6"](./math_formulation_6.jpeg)
!["Mathemtical Formulation 7"](./math_formulation_7.jpeg)

## Why Gradient Descent is more preferred than OLS in multiple linear regression?

OLS gives us the values of all coefficients of `B` very beautifully, so why to use gradient descent. The reason is the inverse operation in the above final equation. The time complexity of matrix inversion by Gauss-Jordan elimination method is `n^3`, which is problematic.

So for OLS technique we can use Scikit-Learn's `LinearRegression` class.