# Simple Linear Regression

Simple Linear Regression is a supervised machine learning algorithm used for regression problems with one input (X) and one output (Y).

| CGPA | Salary |
| :--: | :----: |
|   7  |   9.9  |
|   8  |  10.0  |
|   5  |   4.9  |

Before applying the algorithm, we usually plot the data (e.g., a scatter plot) to check whether the relationship between X and Y appears linear. If the points roughly follow a straight-line pattern, simple linear regression is appropriate; otherwise, other methods may be better.

In the below example we can clearly see that data is not completely linear but *sort of linear*.

!["Sort of Linear Geometrically"](./sort_of_linear_geo.png)

On the other hand, completely linear data would have been like this:

!["Perfectly Linear Geometrically"](./perfectly_linear_geo.png)

**Why our data is non-linear?**

Because in real world data, real world factor effect the data that can't be measured or understood mathematically. For example, interview didn't went well, here we can't determine in mathematical form that how much didn't interview went well.

So these errors or fluctuation are called **stocastic errors**, that can't be determined. Due to stocastic errors our data becomes *sort of linear*.

---

Now if our data was completely linear, we can simply draw a line that passes from all points. This line will be a perfect line for our data. The equation of that line will be:

`y = m * x + c`

!["Perfect Line Geometrically"](./perfect_line_geo.png)

If we find the `m` and `c` for our data, we can predict any new data point according to perfect line.

But unfortunately, our data is not perfectly linear, rather than sort of linear. Now what should we do in this case?

Here again, we will draw a line according to our data points but that line should make minimum error for our data points. This line is known as best-fit line. As our data is not linear, we can't pass line from all data points, so the algorithm will draw a line that passes from all data points very closely, and this is what linear regression does. So the linear regression will find value of `m` and `c`, that makes the line to pass very closely from all data points.

!["Best-fit Line Geometrically"](./best_fit_line_geo.png)

Here, are some example of some lines that we can draw but the best fit is only the red one because it passes from all data point as closely as it can get.

!["Example of Best-fit Lines Geometrically"](./example_of_bestfit_line.png)


## Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("placement.csv")

# Plot a graph to see the distrubution of data
plt.scatter(df["cgpa"], df["salary"])
plt.xlabel("CGPA")
plt.ylabel("Salary (in lpa)")
plt.show()

X = df.iloc[:, 0:1]
y = df.iloc[:, -1]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

# Predicttion
lr.predict(X_test.iloc[2].values.reshape(1, 1)) # the shape of data for prediction is same as the data passed to algorithm for training, in this case (1, 1)

# Best-Fit Line
plt.scatter(df["cgpa"], df["salary"])
plt.plot(X_train, lr.predict(X_train), color="red")
plt.xlabel("CGPA")
plt.ylabel("Salary (in lpa)")
plt.show()
```

Now, let's take a look on the found slope and y-intercept by linear regression.

**Slope**

```python
m = lr.coef_
```

**Y-Intercept**

```python
c = lr.intercept_
```

Now if we want to find the output of some values we can use:

```python
salary = m * cgpa + c
```

## Geometrical or Human Intuition of Simple Linear Regression

If we re-write our equation of simple linear regressin algorithm:

`y = m * x + c`

to

`salary = m * cgpa + c`

Here we have found a mathematical relation between package and cgpa. Now what is human understandable intuition of `m` and `c`.

`m` can also be called as weightage. So it means, that how much `salary` depends on `cgpa`.

- If the value of `m` is small, then salary will depend on cgpa less and vice versa. So more slope more effect, less slope less effect.

`c` is also known as **offset**.

Let's understand the the importance of `c` with example. Suppose there is a feature of `experience` and `salary`.

If we set `c = 0`, the equation will become `salary = m * experience`. Now if there is a fresher with `0` experience, then will he get `salary = 0`. Well, this is not the case. That is why the `c` is considered as an offset that resembles the output.

## Mathematical Interpretation

!["simple_linear_regression_01"](./simple_linear_regression_01.jpeg)

!["simple_linear_regression_02"](./simple_linear_regression_02.jpeg)

!["simple_linear_regression_03"](./simple_linear_regression_03.jpeg)

!["simple_linear_regression_04"](./simple_linear_regression_04.jpeg)

!["simple_linear_regression_05"](./simple_linear_regression_05.jpeg)

!["simple_linear_regression_06"](./simple_linear_regression_06.jpeg)

!["simple_linear_regression_07"](./simple_linear_regression_07.jpeg)

!["simple_linear_regression_08"](./simple_linear_regression_08.jpeg)

!["gradient_descent"](./gradient_descent.jpeg)

!["simple_linear_regression_09"](./simple_linear_regression_09.jpeg)