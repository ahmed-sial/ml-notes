# Mathematical Transformers

There are mainly two types of transformer that we can apply on our data to improve model's perfomance:
- Function Transformer
- Power Transformer

Let's take a look on both but first there is a question.

### Why to apply transformations and what is happened by applying transformation?

#### 1. Make Data More Normal (Gaussian-like)

- Many algorithms (e.g., linear regression, logistic regression, ANOVA) assume data is normally distributed.
- If your data is skewed (e.g., income, population, sales), transformations like `log(x)`, `sqrt(x)`, or `Box-Cox` can reduce skewness.

- **Example**: Income distribution is usually right-skewed. Taking log(income) makes it closer to normal.

#### 2. Stabilize Variance (Homoscedasticity)

- In regression, we assume variance of errors is constant.
- If variance increases with the size of the variable (heteroscedasticity), a transformation (like `log` or `√x`) can stabilize it.

- **Example:** Plot of y vs x shows a cone shape → try log(y) to reduce spread.

#### 3. Linearize Relationships

- Many models (like linear regression) assume a linear relation between features and target.
- If the relationship is curved (e.g., exponential, quadratic), transformations can make it linear.

- **Example:** If `y = exp(x)`, then `log(y) = x` → perfectly linear.

#### 4. Handle Skewness and Outliers

- Highly skewed data can overweight extreme values.
- Log or power transformations compress large values and stretch small ones, reducing the effect of outliers.

- **Example:** Sales data with a few very large values → `log(sales)` balances it.

#### 5. Improve Model Performance

- Tree-based models don’t usually need transformations.
- But linear models, logistic regression, and clustering often improve after transformation because distances and coefficients become more meaningful.

#### In short:

We apply function/power transformations to fix skewness, stabilize variance, linearize relations, reduce outlier impact, and meet model assumptions → ultimately leading to better insights and model accuracy.


## Function Transformer

In machine learning, a **FunctionTransformer** is a tool that allows the application of **arbitrary**, **user-defined functions** or **pre-defined mathematical** transformations to the features of a dataset. It essentially converts a function into a transformer object, making it compatible with the scikit-learn pipeline and other machine learning workflows.

We will take a look on the following types of function transformers:
- Log Transformer
- Reciprocal Transformer
- Sq/Sqrt Transformer
- Custom Transformer

So, we will apply these transformations on our data, and see that if the performance of our model is increasing or not.

As our end goal is to make data normal by using these transformation, so a question arises that *how will we know that if our data is normal or not?*

### How to find if data is normal or not?

- Use `seaborn`'s `displot()` method.
- Use the `pandas` `skew()` method (*if `0` then normal else skewed*).
- Use `QQ Plot` which is the most reliable method for it.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.preprocessing import FunctionTransformer

plt.figure(figsize=(14, 4))
plt.subplot(122)
stats.probplot(X_train["Fare"], dist="norm", plot=plt)
plt.title("QQ Plot")
plt.show()
```
**Explanation of code:**

- plt.subplot(122)
- subplot means you want to put multiple plots inside the same figure.
- Syntax is plt.subplot(nrows, ncols, index):
    - nrows = number of rows of plots
    - ncols = number of columns of plots
    - index = position of the current plot

122 is a shorthand for (1, 2, 2):
- 1 row
- 2 columns
- 2nd position (right side)

The dist parameter tells SciPy which theoretical distribution you want to compare your data against.

- Default: "norm" → Normal distribution.
- You can pass any distribution from scipy.stats (either by name or by passing the distribution object).
- `probplot` can either return the data points (theoretical quantiles & sample quantiles) OR draw the plot.
- By giving plot=plt, you are telling it:
    - “Use matplotlib (plt) to draw the QQ plot automatically.”

### 1. Log Transform

Log transform is one of the simplest transformations on the data in which the log is applied to every single distribution of the data and the result from the log is considered the final day to feed the machine learning algorithms.

Through experiments, it is proven that log transforms performs so well on the right-skewed data. It transforms the right-skewed data into normally distributed data so well.

**When to apply log transform?**
- When data has less negative values, because `log` doesn't apply on negative values.
- If data is right skewed, then `log` transform works well.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

trf = FunctionTransformer(func=np.log1p)
X_train_trans = trf.fit_transform(X_train)
```

### 2. Reciprocal Transform

In this transformation, the reciprocal of every observation is considered. This transform is useful in some of the datasets as the reciprocal of the observations works well to achieve normal distributions.

### 3. Square Transform

Square transform is the type of transformer in which the square of the data is considered instead of the normal data. In simple words, in this transformed the data is applied with the square function, where the square of every single observation will be considered as the final transformed data.

**When to apply square transform?**

- When data is left skewed, square transform works well.

### 4. Square Root Transform

In this transform, the square root of the data is calculated. This transform performs so well on the left-skewed data and efficiently transformed the left-skewed data into normally distributed data.

### 5. Custom Transform

In every dataset, the log and square root transforms can not be used, as every data can have different patterns and complexity. Based on the domain knowledge of the data, custom transformations can be applied to transform the data into a normal distribution. The custom transforms here can be any function or parameter like sin, cos, tan, cube, etc.

A more detailed version to check the statistical assumption can be found [here](./11StatisticalAssumptions.md).

## Power Transformer

PowerTransformer is a data preprocessing technique used to transform numerical features to be more Gaussian-like (normally distributed). This transformation is particularly beneficial for machine learning algorithms that assume or perform better with normally distributed input data, such as linear models, support vector machines, and neural networks.

*This is a general transform, log and square are its special cases.*

There are two types of Power Transformation techniques:
- Box-Cox Transform
- Yeo-Johnson Transform

### Box-Cox Transform

This transform technique is mainly used for transforming the data observations by applying power to them. The power of the data observations is denoted by Lambda(λ). There are mainly two conditions associated with the power in this transform, which is lambda equals zero and not equal to zero. The mathematical formulation of this transform is as follows:

Here the lambda is the power applied to every data observation. Based upon the iteration technique every single value of the lambda is examined and the best fit value of the lambda is then applied to the data to transform it.

Here the transformed value of every data observation will lie between 5 to -5. One major disadvantage associated with this transformation technique is that this technique can only be applied to positive observations. it is not applicable for negative and zero values of the data observations.

!["Box Cox Formula"](./box-cox.png)

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer
# standardize = True to apply scaling automatically (or to apply zero-mean, unit-variance normalization to transformed output), default value for it is True
pt = PowerTransformer(method="box-cox", standardize=True)
X_train_trans = pt.fit_transform(X_train)
```

If we want to apply `box-cox` transform and the data has zero values, so simple hack for it is:

```python
X_train_trans = pt.fit_transform(X_train + 0.000001)
```

To access the lambas value in `box-cox`:

```python
pt.lambdas_
```

### Yeo-Johnson Transform

This transformation technique is also a power transform technique, where the power of the data observations is applied to transform the data. This is an advanced form of a box cox transformations technique where it can be applied to even zero and negative values of data observations also.

The mathematical formulations of this transformations technique are as follows:

!["Yeo-Johnson Formula"](./yeo-johnson.png)

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

pt = PowerTransformer(method="yeo-johnson", standardize=False)
X_train_trans = pt.fit_transform(X_train)
```

## Quantile Transformer

Quantile transformation techniques are the type of feature transformation technique that can be applied to NY numerical data observations. This transformation technique can be implemented using sklearn.

In this transformation technique, the input data can be fed to this transformer where this transformer makes the distribution of the output data normal to fed to the further machine learning algorithm.

Here there is a paramere called output_distribution, which value can be set to uniform or normal.

```python
from sklearn.preprocessing import QuantileTransformer

quantile_trans = QuantileTransformer(output_distribution='normal')
data_transformed = quantile.fit_transform(data)
```

## Function Transforms vs Power Transforms

### 1. Function Transforms

These are general mathematical transformations (e.g., `log`, `sqrt`, `1/x`, `exp`, `abs`, etc.).

#### When to apply:
- When data is **skewed** (especially **right-skewed / long tail**)
  - Example: income, population, house prices
- When you want to **stabilize variance** (reduce heteroscedasticity)
- When you want to **linearize relationships** between features and target
- When scale of features is very large and you want to compress it

#### Examples:
- `log(x)` → reduces right skew, stabilizes variance
- `sqrt(x)` → weaker than log, useful for count data
- `1/x` → can help when large values dominate

> ⚠️ **Limitation:** log/sqrt etc. require **positive values** (sometimes a shift is needed)

### 2. Power Transforms

These are systematic transformations that raise data to a power (e.g., **Box-Cox**, **Yeo-Johnson**).

#### When to apply:
- When you need a **general solution for normalizing data** (instead of guessing log/sqrt/etc.)
- When you want to **make data approximately normal** for models assuming normality:
  - Linear regression (error terms normal & homoscedastic)
  - ANOVA, t-tests
- When you want to **stabilize variance** across groups
- Yeo-Johnson can handle **zero and negative values** (unlike Box-Cox)

#### Examples:
- Box-Cox (`scipy.stats.boxcox`) → only works for strictly positive data
- Yeo-Johnson (`sklearn.preprocessing.PowerTransformer`) → works for positive and negative

> ⚠️ **Limitation:** power transforms assume your data is somewhat continuous (not categorical)

### 🔑 Rule of Thumb:

- If you already know your data is **right-skewed counts/positive-only** → try **log/sqrt transform** first
- If you need a **systematic, automated approach to normalize** (for statistical modeling) → use **Power Transform (Box-Cox/Yeo-Johnson)**
- If your model doesn't require normality (e.g., tree-based models like Random Forest, XGBoost) → **you usually don't need either**