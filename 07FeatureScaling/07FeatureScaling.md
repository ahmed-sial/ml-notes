# Feature Scaling

## What is feature scaling?
Feature scaling in machine learning is a data preprocessing technique that transforms the values of independent variables (features) to a common scale (e.g., between `0-1` or `-1-1`). This process ensures that features with different ranges, units, or magnitudes contribute equally to model training, preventing features with larger values from dominating the learning process.

We do this because many machine learning algorithms work by comparing distances or magnitudes of values.

If features are on very different scales, the algorithm may give more importance to one feature just because of its larger numerical range, not because it’s more important.

*Generally, feature scaling is the last step of feature engineering.*

## Why use feature scaling?

Let's demonstrate the importance of feature scaling with an example.

### Example (Unscaled Data)

Suppose you have a dataset for predicting whether someone will buy a car.
Two features are:

- Age: ranges from 18 to 70
- Income: ranges from 20,000 to 200,000

Now imagine two people:

| Person | Age | Income | 
|---|---|---|
| A | 25 | 40,000 | 
| B | 30 | 60,000 | 

If we calculate the distance between A and B (like algorithms such as **KNN** or **SVM** do):
​
```
distance = sqrt((25-30)^2 + (40000-60000)^2)
distance = sqrt((-5)^2 + (-20000)^2)
distance = sqrt(25 + 400,000,000)
distance = sqrt(400,000,025)
distance = 20,000
```
Here, the difference in income dominates the distance, and age difference is almost ignored because income has much larger values.

## Types of feature scaling

- Standardization
- Normalization

Now let's talk about each of them one by one.

## Standardization

### Overview

Standardization in machine learning is a data preprocessing technique that transforms numerical features to have a *__mean of zero__* and a *__standard deviation of one__*. This process is also known as **Z-score scaling** or **zero-mean scaling**.

### Mathematical Formula

For a feature vector x, standardization is applied as:

$$
z = \frac{x - \mu}{\sigma}
$$

Where:

- `z` = standardized value
- `x` = original value
- `μ` = mean of the feature
- `σ` = standard deviation of the feature

### Geometric Intuition

!["Feature Scaling Geometrically"](feature_scaling_geo.png)

Here we are taking the whole data and placing it in the center (of graph), which is we are centering the mean, a.k.a *mean centering*.

Also we are bringing the data's standard deviation to 1. If the standard deviation is less than 1 before applying standardization, then the data is spread more to bring it to scale of 1, whereas if the data has standard deviation more than 1 before standardization, then it is reduced to 1.

### Example: House Price Prediction

#### Original Dataset

Let's consider a dataset for house price prediction with three features:

| House | Area (sq ft) | Age (years) | Bedrooms | Price ($) |
|-------|-------------|-------------|----------|-----------|
| 1     | 2500        | 5           | 3        | 450000    |
| 2     | 1200        | 15          | 2        | 280000    |
| 3     | 3200        | 2           | 4        | 650000    |
| 4     | 1800        | 25          | 3        | 320000    |
| 5     | 2800        | 8           | 4        | 520000    |

#### Problem Without Standardization

Notice the scale differences:

- **Area**: ranges from 1,200 to 3,200 (scale: thousands)
- **Age**: ranges from 2 to 25 (scale: tens)
- **Bedrooms**: ranges from 2 to 4 (scale: units)

Without standardization, algorithms like k-nearest neighbors or neural networks would be dominated by the "Area" feature simply because of its larger numerical scale.

#### Applying Standardization

##### Step 1: Calculate Statistics

For each feature, calculate mean (μ) and standard deviation (σ):

**Area (sq ft):**

- μ = (2500 + 1200 + 3200 + 1800 + 2800) / 5 = 2300
- σ = 692.82

**Age (years):**

- μ = (5 + 15 + 2 + 25 + 8) / 5 = 11
- σ = 8.83

**Bedrooms:**

- μ = (3 + 2 + 4 + 3 + 4) / 5 = 3.2
- σ = 0.75

##### Step 2: Apply Standardization Formula

**Standardized Area:**

- House 1: (2500 - 2300) / 692.82 = 0.29
- House 2: (1200 - 2300) / 692.82 = -1.59
- House 3: (3200 - 2300) / 692.82 = 1.30
- House 4: (1800 - 2300) / 692.82 = -0.72
- House 5: (2800 - 2300) / 692.82 = 0.72

**Standardized Age:**

- House 1: (5 - 11) / 8.83 = -0.68
- House 2: (15 - 11) / 8.83 = 0.45
- House 3: (2 - 11) / 8.83 = -1.02
- House 4: (25 - 11) / 8.83 = 1.58
- House 5: (8 - 11) / 8.83 = -0.34

**Standardized Bedrooms:**

- House 1: (3 - 3.2) / 0.75 = -0.27
- House 2: (2 - 3.2) / 0.75 = -1.60
- House 3: (4 - 3.2) / 0.75 = 1.07
- House 4: (3 - 3.2) / 0.75 = -0.27
- House 5: (4 - 3.2) / 0.75 = 1.07

#### Standardized Dataset

| House | Std_Area | Std_Age | Std_Bedrooms | Price ($) |
|-------|----------|---------|--------------|-----------|
| 1     | 0.29     | -0.68   | -0.27        | 450000    |
| 2     | -1.59    | 0.45    | -1.60        | 280000    |
| 3     | 1.30     | -1.02   | 1.07         | 650000    |
| 4     | -0.72    | 1.58    | -0.27        | 320000    |
| 5     | 0.72     | -0.34   | 1.07         | 520000    |

### Benefits After Standardization

1. **Equal Feature Importance**: All features now have the same scale (mean=0, std=1)
2. **Algorithm Performance**: Distance-based algorithms work properly
3. **Convergence**: Gradient descent converges faster
4. **Numerical Stability**: Prevents overflow/underflow issues

### Python Implementation Example

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# Initialize and fit the scaler
scaler = StandardScaler()

# fit the scaler to the train test, learn the parameters
scaler.fit(X_train)

# transform the train and test sets
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
*__Remember not to `fit` on test dataset and train both, test and train set.__*

To check what the `StandarScaler` has learned from the data (i.e. **mean** and **standard deviation**), we can use this code.

```python
scaler.mean_
```

`StandardScaler` gives us pandas `Series`, so to convert it into `DataFrame`.

```python
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
```

#### Scatter Plot

```python
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.scatter(X_train['Age'], X_train['EstimatedSalary'])
ax1.set_title("Before Scaling")
ax2.scatter(X_train_scaled['Age'], X_train_scaled['EstimatedSalary'],color='red')
ax2.set_title("After Scaling")
plt.show()
```
**Output:**

!["Scatter Plot Scaling"](scatter_plot_scaling.png)

#### KDE Plot (PDF)

```python
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

# before scaling
ax1.set_title('Before Scaling')
sns.kdeplot(X_train['Age'], ax=ax1)
sns.kdeplot(X_train['EstimatedSalary'], ax=ax1)

# after scaling
ax2.set_title('After Standard Scaling')
sns.kdeplot(X_train_scaled['Age'], ax=ax2)
sns.kdeplot(X_train_scaled['EstimatedSalary'], ax=ax2)
plt.show()
```
**Ouput:**

!["KDE Plot Scaling"](kde_plot_scaling.png)

**NOTE:** *As we have scaled the data, the original distribution of data is not changed. It is same as it was before scaling. Only the scale is changed, distribution remains same.*

### Effect of Outliers

In standardization, the effect of outliers remain the same (obviously the scaled is changed). We have to explicitly handle the outliers in it.

### When to Use Standardization

**Use standardization when:**

- Features have different scales
- Using distance-based algorithms (KNN, SVM, neural networks)
- Using gradient descent optimization
- Features follow approximately normal distributions

**Don't use standardization when:**

- Using tree-based algorithms (Random Forest, Decision Trees)
- Features are already on similar scales
- Working with sparse data where zero values are meaningful

Use the standardization when you are working following algorithms.

!["Feature Scaling Algos"](require_scaling_algos.png)

### Key Takeaway

Standardization ensures that no single feature dominates the learning process due to its scale, leading to more balanced and effective machine learning models.

## Normalization

### Overview

Normalization in machine learning is a data preprocessing technique that transforms numerical features in a dataset to a common scale without distorting the differences in the ranges of values or losing information.

### Types of Normalization

Following are the most common types of normalization.

- MinMax Scaling (most-used)
- Mean Normalization
- MaxAbs Scaling
- Robust Scaling

Some other normalization techniques can be found on scikit-learn documentation.

### MinMax Scaling

#### Formula
$$
X_{scaled} = \frac{X_i - X_{min}}{X_{max} - X_{min}}
$$

#### Description

MinMax scaling transforms features to a fixed range, typically `[0, 1]`. It preserves the original distribution shape but scales all values proportionally.
Example: House Prices (in thousands USD)

**Original data:** `[120, 250, 180, 350, 480]` (House prices from a real estate dataset)

**Calculations**:

```
X_min = 120
X_max = 480
Range = 480 - 120 = 360
```

#### Scaled values:

```
120 → (120-120)/(480-120) = 0/360 = 0.00
250 → (250-120)/(480-120) = 130/360 = 0.36
180 → (180-120)/(480-120) = 60/360 = 0.17
350 → (350-120)/(480-120) = 230/360 = 0.64
480 → (480-120)/(480-120) = 360/360 = 1.00
```

Result: ```[0.00, 0.36, 0.17, 0.64, 1.00]```

#### Geometric Intuition

!["MinMax Scaler Geometrically"](minmax_geo.png)

Here we squish the whole data into the range of `[0, 1]`. We place the data into unit circle in case of `2-D` data and place into unit cube in case of `3-D` data, and into unit hyper-cube for higher dimensions.

#### Python Implementation

We are working with wine dataset in this example.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# fit the scaler to the train set, it will learn the parameters
scaler.fit(X_train) # we find the min and max value

# transform train and test sets
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
Here the data we get is in `Series` format so we will convert it into `DataFrame`.

```python
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
```
**Note:**
- *Here we can only gaurantee minimum value and maximum value but not mean and standard deviation like in standardization process.*
- *The distribution of data here remains the same as original data, only the scaled is changed from `[0, 1]` (sometimes the shape of distribution can change but it is rare).*

#### Effect of Outliers

As the data is squished to range of `[0, 1]` the outliers are also compressed to range of 0 and 1, which effect the outliers impact.

#### When to Use

- When you need bounded values (0 to 1).
- For algorithms sensitive to feature scale (neural networks, KNN, SVM)
- When features have different units/scales
- Avoid when: Data has outliers (they compress the majority of values)

### Mean Normalization

#### Formula

$$
X_{scaled} = \frac{X_i - X_{mean}}{X_{max} - X_{min}}
$$
- After Scaling we will get the value in the range of `[-1, 1]`.

#### When to use

- Used when we want centered data.

### MaxAbs Scaling

#### Formula

```
X_scaled = X_i / |X_max|
```
Where |X_max| is the maximum absolute value in the feature.

#### When to use

- Used when the data is sparse (with many zeros).
- When you want to preserve the sign of values
- For data that's already centered around zero
- **Advantage**: Doesn't shift/center the data, only scales it

### Robust Scaling

#### Formula

```
X_scaled = (X_i - Q2) / (Q3 - Q1)
```
**Note:** *It is robust to outliers.*

#### When to Use

- When data contains outliers
- For skewed distributions
- When median/IQR better represent data than mean/std
- **Advantage**: Outliers don't dominate the scaling process

---

## Comparison Summary

| Technique | Range | Preserves | Best For | Sensitive to Outliers |
|-----------|-------|-----------|----------|----------------------|
| **Min-Max** | `[0, 1]` | Distribution shape | Bounded values needed | Yes (very) |
| **Mean Normalization** | Unbounded | Normal distribution | Normal distributions | Yes |
| **MaxAbs** | `[-1, 1]` | Sparsity & signs | Sparse data | Somewhat |
| **Robust** | Unbounded | Relative distances | Data with outliers | No |

## Standardization vs Normalization

- Use **Standardization** when data is roughly Gaussian or when algorithm assumes normality.

- Use **Min–Max** Normalization when you know bounds are important (like NN or image pixel data `[0–255 → 0–1]`).

- If **outliers** are present → **Standardization** is usually safer.