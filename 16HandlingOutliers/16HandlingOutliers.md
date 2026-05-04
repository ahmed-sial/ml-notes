# Outliers

Outliers are data points that significantly differ from other observations in a dataset, lying far outside the general pattern or range of the data. They can arise from data entry errors, measurement mistakes, natural variations, or unique but valid circumstances, and their presence can distort statistical analysis. Identifying and appropriately handling outliers is crucial for ensuring the accuracy and reliability of data analysis.

We can see the effect of outliers by this picture.

!["Outlier Effect"](./outliers.png)

This is an example of Linear models (just for demonstration).

As we can see that the best-fit line has changed due the outlier in image on left, but if we remove that outlier, as in right image the best-fit line has changed. 

**Important Note:**

*Here the point to note is that the true representation of the data is the second one, but the representation was changed due to outlier in the first image. That's how the outliers can effect our model.*

But sometimes the outliers are not dangerous and are crucial for our model, so it is our duty to detect when outliers are dangerous and when they are not.

## When is outlier dangerous?

Let's understand this with a couple of examples.

- Suppose in survey we are asking ages of people. Most of the ages lie in range from `0-90`, but suppose one of the age is `300`. So this is a pure outlier. Here we have to handle that outlier.

- But if we are working with anomaly detection algorithms we are looking for anomalies like in credit card detection. In this case, we are actually looking for potential outliers, so if we remove outliers here, we can't see the anomalies. 

## Effect of outliers in ML algorithms

Some algorithms that are effected by outliers are as follows:

- Linear Regression
- Logistic Regression
- Adaboost
- Deep Learning

All of these algorithm work with weights. So one way to detect that if our outlier will effect our model is to see if we are working with weight based algorithms.

## How to treat outliers

Here are few ways to handle outliers in our data:

1. **Trimming:** 

Completely removing the outliers from the data. Disadvantage of this technique is that if our data is less, then after removing outliers our data will become thin. On the other hand, the advantage of this technique is that is very fast.

2. **Capping:** 

In this technique we draw a limit on the outliers, and treat all data points as outliers that exceed those limits. This only works for normal distribution.

Lets discuss this with an example:

Suppose we have data from `-5` to `103`. So in this case we draw a lower limit of `1` and upper limit of `100`. The points exceeding these limits are treated as outliers. After that we will replace all those numbers that exceed outliers with the value of their corresponding limit.
So,

`[-5..0..103]` --> `[1, 1, 1, 1, 1, 1, 1..100, 100, 100, 100]`

3. **Treating like missing values:**

We can treat all the outliers as missing values and handle them with different missing value techniques.

4. **Discretization:**

Another way is to do discretisize or binning to handle outliers.

The most commonly used are *Trimming* and *Capping*.

## How to detect outliers?

1. **Normal Distribution:**

If our data is normally distributed, then we can easily detect the outliers.

If any of our distribution in less than `μ - 3σ` or greater than `μ + 3σ` is considered as an outlier.

!["IQR Outlier Detection For Normal Distribution"](./iqr_outlier_detection.png)

2. **Skewed Distribution:**

If our data is skewed, right or left then we use Interquartile Proximity Rule. Here we plot box-plot and use the formula `Q1 - 1.5*IQR` for minimum value in data and `Q3 + 1.5*IQR` for maximum value. Those data point that exceed minimum and maximum data points are considered as outliers.

!["Box Plot"](./boxplot.png)

3. **Other Distribution:**

For other types of distribution apart from normal and skewed, we use percentile based approach.

!["Percentile Based Approach"](./percentile_approach.png)

In this technique, we select the our limits based on our business problem, and treat all the values exceeding those limits as outliers, like the above picture where the values below `2.5%` and above `97.5%` are treated as outliers.

## Techniques for outlier detection and removal

Here are the techniques we will use for outlier detection and removal:

- Z-score treatment
- IQR based filtering
- Percentile approach
- Winserization

## Z-score Treatment

- The main assumption for this techniques that makes it work well is that the column on which we want to work on with z-score technique should be **normally distributed**.

Now we have understood how to detect the outliers, we can either do **Trimming** or we can do **Capping**.

### Python Implementation

Here we are taking a dataset of placement, which contains following features:

- `cgpa`
- `placement_exam_marks`
- `is_placed`

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("placement.csv")

# Check if distribution in normal or not
plt.figure(figsize=(16, 5))
plt.subplot(1, 2, 1)
sns.histplot(df["cgpa"], kde=True)

plt.subplot(1, 2, 2)
sns.histplot(df["placement_exam_marks"], kde=True)
plt.show()
```

Now suppose the `cgpa` is normallly distributed, but `placement_exam_marks` is right skewed.

```python
# Some mathematical analysis of 'cgpa'
print("Mean: ", df["cgpa"].mean())
print("Std Deviation: ", df["cgpa"].std())
print("Min: ", df["cgpa"].min())
print("Max: ", df["cgpa"].max())
```

Now let's find the boundary values of our data, according to the formula `μ - 3σ` and `μ + 3σ`.

```python
# Find the boundary values for the 'cgpa'
print("Max allowed: ", df["cgpa"].mean() + 3 * df["cgpa"].std())
print("Min allowed: ", df["cgpa"].mean() - 3 * df["cgpa"].std())
```
Now these values will be the our min and max values that are allowable and not considered outliers, but the values that exceeds these values will be considered outliers.

```python
# Store the max and min allowed
min_allowed = df["cgpa"].mean() - 3 * df["cgpa"].std()
max_allowed = df["cgpa"].mean() + 3 * df["cgpa"].std()

# Find the outliers
df[(df["cgpa"] > max_allowed) | (df["cgpa"] < min_allowed)]
```

### Trimming

**Simple Trimming**

```python
# Get the dataframe without outliers
trimmed_df = df[(df["cgpa"] < max_allowed) & (df["cgpa"] > min_allowed)]
```
**Trimming Using Z-score:**

`Xi' = (Xi - μ) / σ`

```python
# Calculate z-score
df["cgpa_zscore"] = (df["cgpa"] - df["cgpa"].mean()) / df["cgpa"].std()
```
Now we will keep only those records whose z-score is: `-3 <= z-score <= +3`

```python
trimmed_df = df[(df["cgpa_zscore"] < 3) & (df["cgpa_zscore"] > -3)]
```
### Capping

```python
# Find the upper and lower limit
upper_limit = df["cgpa"].mean() + 3 * df["cgpa"].std()
lower_limit = df["cgpa"].mean() - 3 * df["cgpa"].std()

# Filter based on the limits found
df["cgpa"] = np.where(
    df["cgpa"] > upper_limit,
    upper_limit,
    np.where(
        df["cgpa"] < lower_limit,
        lower_limit,
        df["cgpa"]
    )
)
```

## IQR Treatment

- We use this method when our distribution in **skewed**, either right or left.
- The IQR proxmity rule works well for skewed data.
    - IQR Proximity Rule : Minimum: `Q1 - 1.5*IQR` and Maximum: `Q3 + 1.5*IQR`

**Python Implementation**

```python
# Find IQR
perc25 = df["placement_exam_marks"].quantile(0.25)
perc75 = df["placement_exam_marks"].quantile(0.75)
iqr = perc75 - perc25

# Find the upper and lower limit
upper_limit = perc75 + 1.5 * iqr
lower_limit = perc25 - 1.5 * iqr

# Get the outliers
df[df["placement_exam_marks"] > upper_limit]
df[df["placement_exam_marks"] > lower_limit]
```
### Trimming

```python
new_df = df[(df["placement_exam_marks"] < upper_limit) & (df["placement_exam_marks"] > lower_limit)]
```

After doing this, we can even plot the PDF or box-plot to see the distribution.

### Capping

```python
new_df_cap = df.copy()
new_df_cap['placement_exam_marks'] = np.where(
    new_df_cap['placement_exam_marks'] > upper_limit,
    upper_limit,
    np.where(
        new_df_cap['placement_exam_marks'] < lower_limit,
        lower_limit,
        new_df_cap['placement_exam_marks']
    )
)
```

## Percentile Approach

### What is percentile?

**Definition:**
The `p-th` percentile is the value below which `p%` of the data falls.

For example:

- The 25th percentile (Q1) means 25% of the data values are less than or equal to this number.
- The 50th percentile (median or Q2) means 50% of the data values are less than or equal to this number.
- The 90th percentile means 90% of the data values are less than or equal to this number.

**Formula (General Idea)**

If the dataset has N values, sorted in ascending order:
Position of the `p-th` percentile = `(p / 100) * (N + 1)`
- If the result is an integer → pick that position.
- If not an integer → interpolate between nearest positions.

### Hanling outliers with percentile approach

- Instead of using all data, we clip (cap) extreme values at certain percentiles.
1. **Choose thresholds** (often the 1st and 99th percentiles, or 5th and 95th percentiles).
    - For example, in a dataset, values below the 1st percentile are considered too low (outliers), and values above the 99th percentile are too high (outliers).

2. **Cap or remove values**:
- **Capping (Winsorization)**: Replace extreme values with the boundary percentile.
    - If a value is below the 1st percentile, replace it with the 1st percentile value.
    - If above the 99th, replace it with the 99th percentile value.
- **Removal**: Simply drop values outside the chosen percentile range.

**Note:**

*The important thing to note here is that the upper limit and lower limit should be symmetrical, if we select lower limit as 1 percentile then upper should be 99 percentile. The point is that the sum of upper and lower percentile should be 100.*

### Python Implementation

- **Here the larger the value of threshold or percentile, the better because if we are taking higher value of percentile the less data is removed.**

```python
# Set the threshold
upper_limit = df["height"].quantile(0.99)
lower_limit = df["height"].quantile(0.01)

# Get the outliers
df[(df["height"] >= upper_limit) | (df["height"] <= lower_limit)]
```

#### Trimming

```python
new_df = df[(df["height"] <= upper_limit) & (df["height"] >= lower_limit)]
```
#### Capping (Winserization)

```python
# Capping --> Winsorization
df['Height'] = np.where(df['Height'] >= upper_limit,
        upper_limit,
        np.where(df['Height'] <= lower_limit,
        lower_limit,
        df['Height']))
```

## Note

*After handling outlier, always check the distribution and mathematical analysis of data before and after of outlier handling, and respond accordingly.*