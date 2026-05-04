# Encoding Numerical Features

Here we will discuss to convert numerical features to categorical. But the question arises:

**Why do we want to encode numerical data to categorical when our most ML algorithms work on numerical data?**

Here are the main reasons why you might encode numerical data as categorical:

**1. Handle Non-linear Relationships:**
- Some numerical variables don’t have a smooth linear relationship with the target.
- **Example**: Age vs. probability of buying insurance. The effect might not increase linearly — teenagers and elderly might buy less, while middle-aged groups buy more.
- By grouping ages into bins (e.g., 0–18, 19–30, 31–50, 50+), you capture that non-linear pattern better.

**2. Reduce Noise:**
- Raw continuous values may have a lot of small fluctuations.
- Binning (turning into categories) smooths the data and makes patterns clearer.
- **Example:** Income values vary wildly, but grouping into “low / medium / high income” reduces noise.

**3. Handle Outliers:**
- Extreme values can negatively impact models.
- **Example**: Annual income = $10M (rare outlier) may distort model learning.
- By binning, you cap such outliers into a “very high” category instead of letting them skew the scale.

**4. Improve Interpretability:**

- Categories are easier to explain to stakeholders.
- **Example:** “Risk score = High / Medium / Low” is much more interpretable than “Risk score = 72.39”.

**5. Help Tree-based Models:**

- Decision trees (and ensembles like Random Forests, XGBoost) naturally split values, but pre-binning can sometimes improve stability and reduce overfitting.

**6. Meet Model Assumptions:**
- Some models (like Naive Bayes for categorical data) or algorithms in finance/medicine expect categorical input instead of raw continuous values.

The two famous techniques to convert numerical to categorical is:
- Discretization (Binning)
- Binarization

## Discretization (Binning)

Discretization is the process of transforming continuous variables into discrete variables by creating a set of contiguous intervals that span the range of the variable's values. Discretization is also called **binning**, where bin is an alternative name for interval.

Suppose we have data like:
    
    [23, 23, 4, 1, 2, 55, 66, ...]

To convert this numerical data into categorical we can do this:

    [0-10, 11-20, ...]

Now, we can categorize each numerical value into these categories.

### Why use Discretization:

#### 1. To handle outliers

Discretization helps reduce the impact of extreme values by grouping them into a specific bin rather than treating them as continuous outliers.

**Example:**
Suppose you have income data:

`Income = [30K, 50K, 100K, 1M, 10M]`

Here, `1M` and `10M` are extreme outliers.

**Without Discretization:**

Outliers like `10M` might skew the model's learning.

**With Discretization:**

Group incomes into bins:

- Low: 0–100K
- Medium: 100K–1M
- High: 1M+
Resulting categories: `['Low', 'Low', 'Low', 'High', 'High']`

The outliers are now treated as part of the "High" bin, reducing their impact.

#### 2. To improve the value spread

Sometimes, a continuous variable has most of its values concentrated in a small range, while a few values are far apart. This uneven spread can make it hard for a machine learning model to learn effectively. Discretization helps by grouping values into bins, creating a more balanced representation.

### Types of discretization

- Unsupervised Binning
    - Equal Width Binning (Uniform Binning)
    - Equal Frequency Binning (Quantile Binning)
    - K-Means Binning

- Supervised Binning
    - Decision Tree Binning (Rarely used)

- Custom Binning

Now lets' discuss each one of them:

### Equal Width Binning (Uniform Binning)

- Here the size of each bin will be equal or uniform.

**Example:** We have students score card for a particular test where the lowest and highest marks he could score is 0 and 100 respectively.
So now, lets say we want to create 10 bins for representation of the scores data. So now to create bins of equal sizes, we use the formula. 

$$
\text{Bin Size} = \frac{MaxValue - MinValue}{NumberOfBins}
$$

*The number of bins are predefined by us.*

So `bin1` will represent scores between `0–10`, `bin2` will represent scores between `10–20` and so on. Once the bins have been created, we will segregate the scores in each of these bins. Now we can plot a histogram to check the distribution of data.

**Advantages:**
- Able to handle outliers.
- The spread of data does not change while doing this type of binning.

### Equal frequency Binning (Quantile Binning)

- Here, the width of each bin is not same

!["Quantile Binning"](./quantile_binning.png)

Let's say we select the bin or interval or quantile size equal to `10`. So each interval will contain `10%` of total observations. So we will go from `0` to that age that will have tenth percentile value. Suppose it is `16`. So between `0-16`, `10%` of population resides. Here the width of interval is not same, but the amount of people are same.

*The interval (or bin or quantile) are predifine by us.*

This type of binning is used more compared to uniform binning.

**Advantages:**
- Handles outlier very good.
- Makes the value spread uniform as the value density is same.

### K-Means Binning

We use the K-Means clustering algorithm to make clusters.
This algorithm can cluster data in N-dimensions.

**When to Use?**
- It is used when our data is spread in the form of clusters.
- Each cluster is represented by a centroid (a central point of the cluster).

**How It Works?**

**1. Random Initialization**
- Randomly, `k` centroids are placed (where k is the number of clusters we want).

**2. Distance Calculation**
- For each data point, the distance to all centroids is calculated.
- The most common distance measure is **Euclidean distance**.

**3. Assign Points to Closest Centroid**
- Each data point is assigned to the cluster of the centroid that is closest to it.
- This step forms temporary clusters.

**4. Recalculate Centroid**
- After assignment, a new centroid is calculated for each cluster.
- The centroid is simply the mean position of all data points in that cluster.

**5. Repeat Until Convergence**
- Steps 2 to 4 are repeated.
- The centroids keep shifting positions as points are reassigned.
- The algorithm stops when:
    - Centroids do not change significantly, or
    - The assignments of points remain stable.

**Final Note**
- The final centroid represents the center of a cluster.
- The value of the centroid is considered the representative value of the bin (cluster).

### Custom/Domain Based Binning

To implement this we cannot use scikit learn, we will have to use pandas for this purpose

Custom-based domain binning refers to discretizing continuous data into specific bins based on domain knowledge or predefined rules, rather than relying on algorithms like K-Means or Equal-Width Binning. This method leverages expertise about the data and its context to create meaningful intervals.

### Python Implementation

```python
from sklearn.preprocessing import KBinsDiscretizer

# strategy = ["uniform", "quantile", "kmeans"]
# encode = ["onehost", "onehot-dense", "ordinal"]
kbin = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="kmeans")

X_train_trf = kbin.fit_transform(X_train)
```

Access the number of bins by:

```python
kbin.n_bins_
```

Access the actual intervals by:

```python
kbin.bin_edges_
```

## Binarization

Binarization is the process of converting continuous data into binary (two possible values: 0 or 1) based on a specific threshold or condition. It simplifies the data, making it suitable for algorithms that require binary input or for highlighting specific distinctions in the data.

!["Binarization Example"](./binarization.png)

**Example:**

One of the best use case for binarization is in image processing. In image processing, we have colored images in which each pixel of image has values ranging from `0-255`. If we want to convert the image to black-and-white we will initialize a threshold value of `127.5` (half of `255`). If the value of pixel is less than threshold, we will mark the image's pixel value as `0` else `1`.

### Python Implementation

```python
from sklearn.preprocessing import Binarizer
# threshold = 0 -> feature value below or equal to this are replaced by 0, above it by 1.
b = Binarizer(copy=False)
```