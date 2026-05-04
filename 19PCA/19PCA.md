# Principal Component Analysis

PCA stands for Principal Component Analysis, a statistical technique that reduces the number of dimensions in large, complex datasets while retaining the most important information and variance within the data. It works by transforming original variables into a smaller set of new, uncorrelated variables called principal components, which can simplify data analysis, improve model performance, and aid in data visualization.

PCA is a feature **extraction technique**, not a feature selection technique, because it creates new, uncorrelated features (principal components) by combining the original features, rather than selecting a subset of the original features.

PCA is an unsupervised machine learning problem, we only have input feature of data and no target features.

**Example**

Imagine a photographer taking a picture of a real-world 3D scene (like a person or an object).

The real world has 3 dimensions (height, width, depth).

The camera sensor/photo is 2D (height × width).

When the photographer takes a photo, the depth information (3rd dimension) gets projected onto a flat 2D plane, now if at certain point the photographer tries to capture the picture and if the players are not seen clearly in the picture like they are conjusted or so close then the photo will not clearly show the players, as a result the photographer moves to another place to capture a photo that covers everything.

The photo still keeps most of the important details (shapes, structures, shadows), even though one dimension is lost.

## Advantages

1. **Dimensionality Reduction**

    - Removes redundant and correlated features.
    - Makes large datasets easier to process and visualize.
    - **Example**: From thousands of pixels in an image → just 50–100 meaningful components.

2. **Noise Reduction**
    - PCA focuses on components with the most variance (signal).
    - Small-variance components (often noise) are dropped.
    - Improves generalization in ML models.

3. **Faster Computation**
    - Lower dimensional data = faster training/testing.
    - Useful in real-time systems (e.g., self-driving cars).

4. **Visualization**
    - High-dimensional data (100s or 1000s of features) can be reduced to 2D or 3D for visualization.
    - Helps in understanding structure/clusters in data.

5. **Handles Multicollinearity**
    - If features are highly correlated, PCA combines them into fewer uncorrelated components.
    - Useful in regression and ML where multicollinearity is problematic.

## Disadvantages

1. **Loss of Interpretability**
    - Principal components are linear combinations of original features.
    - Hard to explain results in terms of the original variables.
    - **Example**: Instead of "age" or "income", you get "0.6×age + 0.8×income".

2. **Information Loss**
    - If too many components are dropped, important details may be lost.
    - Trade-off between dimensionality reduction and accuracy.

3. **Assumption of Linearity**
    - PCA only captures linear relationships between features.
    - Nonlinear structures are ignored (for that, we use Kernel PCA, t-SNE, UMAP, etc.).

4. **Scaling Sensitivity**
    - PCA is sensitive to the scale of features.
    - **Example**: A feature measured in kilometers may dominate one measured in meters unless standardized first.

5. **Variance ≠ Importance**
    - PCA assumes directions with maximum variance are most important.
    - But sometimes, low-variance features are still important (e.g., in fraud detection, rare events matter).

6. **Computationally Expensive (for very large data)**
    - PCA requires computing eigenvectors and eigenvalues of the covariance matrix.
    - For extremely high-dimensional data, this can be heavy.

## Geometric Intuition

Before understanding PCA, we should have a little understanding of feature selection.

**Feature selection** in machine learning is the process of selecting a subset of relevant features (input variables) from a dataset to be used in building and training a machine learning model. The goal is to identify and retain only those features that contribute significantly to the model's predictive power, while eliminating irrelevant or redundant features. 

Now suppose we have a dataset.

|rooms|grocery_shops|price
|:---:|:---:|:---:|
|4|3|60|
|2|2|10|
|1|6|90|
|4|0|30|

We are asked to remove one column from the dataset, so obviously we remove the `grocery_shops` column because it has no impact on the model.

This dataset was small so we came to know which feature to drop and which feature to keep, but we will encounter big datasets. How to cater those datasets?

Let's understand that by taking the same example above to understand geometric intuition.

!["Feature Selection Geometrically"](./feature_selection.png)

Now in the picture, we can see that the rooms vary very much but grocery shops don't. Infact, there is not direct relationship between rooms and grocery shops.

Now, if we come across this scenerio, how will we know which to select?

**We will solve this by keeping that feature who will have more spread of data on that particular axis, after projecting it onto that axis.**

Like in the above picture, when we project the points on `x-axis` the spread of data is large as compared to `y-axis`. So will select that feature, who has more data spread, i.e. in this case *rooms*.

We can also relate this to variance. We will choose that axis on which there is more variance.

That is how we can do feature selection, when we don't know which feature is more important than the other.

Now let's discuss the problem with feature selection.

Suppose now we have dataset:

|rooms|washrooms|price
|:---:|:---:|:---:|
|4|3|60|
|2|2|10|
|1|6|90|
|4|0|30|

We have washrooms instead of grocery shops.

If we are asked to remove the columns that are not necessary, we can't do that on this dataset because now the rooms as well as washrooms are important for our data. Here in this case feature selection can't help us. Let's see that mathematically.

!["Feature Selection Geometrically"](./feature_selection_2.png)

Here if we use the projection technique, we can't know which feature to select because both have same spread or variance of the data.

Now to solve this problem, we have feature extraction.

In feature extraction, we will see that both the columns, i.e. `rooms` and `washrooms` are of equal importance, and we can't remove any of them. So we will use the feature extraction and create a completely new column from the previous one, like in this example we will create a column name `flat_size` and we will completely forget the previous columns. Actually, this is what PCA does.

So, PCA forgets existing features, creates new features from those existing features, selects subset from new features that it thinks are most important.

Now let's see the geometric intuition of it, that how we will select one feature from two (rooms and washrooms).

Here what PCA will does is that it will create a new set of coordinate axis. It will rotate the existing coordinate axis and creates a new coordinate axis. Now those new axis will be called `room'` and `washroom'`.

!["PCA Geometrics"](./pca_geomtrically.png)

If we forget the old coordinate axis and look on the new coordinate axis, the projection of data points on the new `x-axis` is more than the `y-axis`. Now by looking on it geometrically, we will decide to keep `room'` and remove `washroom'`.

Here the `room'` (PC1) and `washroom'` (PC2) are called **Principal Components**.

After we shift the axis, we will get the same amount of principal components that of total amount of features in our original data. So, we will select the PC1 that is `room'` because our variance on it is more that PC2 `washroom'`. We will transform our whole data points according to PC1, because that the one we selected.



*Here we have used 2-D but PCA can be applied to N-D.*

## Why variance is important?

### What is variance?

- Variance measures how much the data points spread out from the mean.
- It tells us the degree of variability in the dataset.

**Formula**

!["Variance Formula"](./var_formula.png)

**Example**

Suppose you have exam scores of 5 students: `[70, 82, 68, 90, 95]`

- **Mean** = `(70, 82, 68, 90, 95)/5 = 79`

- **Difference from mean** = `[-9, -7, -11, 11, 16]`

- **Squared Difference** = `[81, 49, 121, 121, 256]`

- **Variance** = `(81 + 49 + 121 + 256) / 5 = 125.5`

- **The large variance tells us scores are spread out.**

`Spread of data != Variance` but `Spread of data ∝ Variance`

### What is Mean Absolute Deviation (MAD)?

- MAD also measures spread, but instead of squaring the differences, it takes the absolute value.

**Formula:**

!["Mean Absolute Deviation Formula"](./mad_forumla.png)

**Example (same data):**
- **Absolute differences** = `[9, 7, 11, 11, 16]`
- **MAD** = `(9 + 7 + 11 + 11 + 16) / 5 = 10.8`

**MAD is simpler and smaller in scale compared to variance.**

## Why we use variance instead of mean absolute deviation?**

**(a) Mathematical Convenience**

- Squaring is smooth and differentiable (good for calculus, optimization, ML).
- Absolute values are not smooth at 0 (harder for gradient-based learning).

Example:
- Derivative of `(𝑥−𝜇)^2 = 2(𝑥−𝜇)` → easy to use.
- Derivative of `∣𝑥−𝜇∣` is undefined at `0`.

**(b) Amplifies Large Deviations**

- Squaring emphasizes outliers and large variations.
- PCA is about finding directions with maximum spread (variance).
- Using MAD would "downplay" large variations.

**Example:**

- Data: [10, 10, 10, 50]
- Mean = 20
- Variance = very large (because of 50 far away).
- MAD = moderate.

**Variance highlights that 50 is special → PCA keeps that direction.**

**(c) Linear Algebra Connection**

- Variance connects directly to covariance matrices, which PCA uses.
- Covariance matrix = captures how features vary together.
- Eigenvalues of covariance matrix = variances in new directions.

**Without variance, PCA (based on eigen decomposition) would not work.**

## 4. Importance of Variance in PCA

- PCA = Principal Component Analysis.
- Goal: Find directions (principal components) that capture maximum variance.
- Why? Because high variance directions contain most information about the data.

**Example:**

Imagine you take a photo of a 3D object and project it into 2D:
- If you project onto a direction with low variance, all points look similar (you lose details).
- If you project onto a high variance direction, you preserve differences in data → better representation.

**Python Implementation of PCA importance**

```python
import numpy as np
import matplotlib.pyplot as plt

# Sample data (2D points)
np.random.seed(42)
x = np.random.normal(0, 1, 50)
y = 2 * x + np.random.normal(0, 1, 50)
data = np.vstack((x, y)).T

# Calculate mean
mean = np.mean(data, axis=0)

# Variance and MAD (along x-axis for simplicity)
variance_x = np.mean((x - np.mean(x))**2)
mad_x = np.mean(np.abs(x - np.mean(x)))

# PCA direction (first principal component)
cov_matrix = np.cov(data.T)
eigvals, eigvecs = np.linalg.eig(cov_matrix)
pc1 = eigvecs[:, np.argmax(eigvals)]

# Plot data with variance vs MAD
plt.figure(figsize=(14, 5))

# Plot 1: Data spread with mean and PCA direction
plt.subplot(1, 2, 1)
plt.scatter(data[:, 0], data[:, 1], alpha=0.6, label="Data Points")
plt.scatter(mean[0], mean[1], color="red", marker="x", s=100, label="Mean")
plt.quiver(mean[0], mean[1], pc1[0], pc1[1], angles="xy", scale_units="xy", scale=1.5, color="green", label="PC1 (max variance)")
plt.title("Data and Principal Component")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.legend()

# Plot 2: Variance vs MAD along X-axis
plt.subplot(1, 2, 2)
bars = plt.bar(["Variance", "MAD"], [variance_x, mad_x], color=["blue", "orange"], alpha=0.7)
plt.title("Variance vs MAD (X-axis spread)")
plt.ylabel("Value")

# Annotate bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.05, round(yval, 2), ha="center", va="bottom")

plt.tight_layout()
plt.show()
```

!["PCA vs MAD Geometrically"](./pca_vs_mad.png)

Here’s the visual explanation:

**Left Plot:**
- Blue dots = data points.
- Red "X" = mean of data.
- Green arrow = first principal component (PC1) → the direction with maximum variance.

**Right Plot:**
- Shows numerical comparison:
    - Variance (blue) is larger because it squares differences.
    - MAD (orange) is smaller since it uses absolute distances.

This illustrates why PCA chooses variance: it highlights the direction with maximum spread (information), not just average deviation.

Let's understand why variance is important with a geometrical explanation.

!["PCA Importance Geometrically"](./pca_importance.png)

We have drawn this scatter plot. Now suppose the our model's task is to differenciate between these green and red points. If we do PCA, and convert it into `1-D`, we will face a problem.

If we project all point on `x-axis`, the distance between red and green point will be `d` which is comparable and approximately equal to actual distance. But if we project all points on `y-axis`, the distance will be `d'` which is not comparable to actual distance. The actual distance will be lost if we projected points on `y-axis`.

*That is why variance is important. When we bring data from higher dimension to lower dimension, the relation of data points with each other is mantained by maximizing variance.*

This is just like that photographer example. Like in above picture, when photographer takes photo from `x-axis`, he will cover maximum variance (maximum players photo), but if he takes photo from `y-axis` the gap is so less and photo will not be clear.

So, our **end goal will be to maximize variance**.

## Problem Formulation

Now we will dicuss that what PCA solves mathematically. As we know, all the algorithm are mathematical models, so they all need a **mathematical objective function** that they try to solve and provide a solution to problem. Here, we will dicuss that mathematical function for PCA.

Suppose we have a data in `2-D` and we want to reduce it to `1-D`. We have data spread like this:

!["Reference Image 1"](./problem_formulation_1.png)

We have to find single axis *(because we are reducing from 2-D to 1-D)*, on which we can project our data, and get as good result on that single axis as good we got on `2-D`. That axis can be anywhere, we don't know, so we will find.

To understand this let's take an example of single point. A point is also a vector. So we want to project the vector, let's call it `x` on another vector that is a unit vector `u`. We are only interested in the direction of `u` not in magnitude. So in a way, we want to find that unit vector `u`.

Let's project that point `x` (also a vector), on unit vector `u`.

!["Reference Image 2"](./problem_formulation_2.png)

When we project on vector on another, the formula for projection `proj` is:

```
proj = (u.x) / |u|
```

The magnitude on `u` is `1`, so:

```
proj = u.x (dot product)
```
or

```
proj = u^T.x = x1x2 + y1y2
```

The projection `proj` will be a scalar. In other words, the projection of vector `x` on unit vector `u` will be a **number**.

Here we have taken single point, like this there will be many points and we will project all of them on unit vector `u`, and after every projection we will get a scalar, which is the length of that vector `xi` on unit vector `u`.

Now as our end goal for PCA is to maximize variance. So which unit vector will be best that maximizes the variance when all the points are projected on it.

Suppose we have `n` vectors that we want to project on unit vector `u`. To project all of them let:

```
[u^T * x1], [u^T * x2], [u^T * x3] ... [u^T * xn]
```

The general formula for variance is:

!["Reference Image 3"](./problem_formulation_3.png)

Now to calculate the variance for all those `n` points using this formula:

!["Reference Image 4"](./problem_formulation_4.png)

Now, mathematically we will use PCA to find the unit vector `u` for which the whole quantity above picture will be maximum or that unit vector `u` on which the variance of projected points will be maximum.

This above picture is acutally mathematical objective function. The PCA will acutally solve this function and gives us the direction of unit vector `u` where we will get the maximum variance. Here this has become optimization problem.

To understand further solution we have to understand some other terms.

Variance is a metric for single axis, we can't get variance for more than one axis (or more than one variable), so to solve this covariance came into picture.

## Covariance (pairwise relationship)

**Definition**:  
Covariance measures how two random variables **vary together**.

For two variables X and Y:

!["Reference Image 5"](./problem_formulation_5.png)

Sample version (for n points):

!["Reference Image 6"](./problem_formulation_6.png)
---

### Intuition

- If X and Y **increase together** → covariance is **positive**.  
- If one increases while the other decreases → covariance is **negative**.  
- If they are unrelated → covariance is **close to 0**.

---

### Example

Suppose study hours X and exam scores Y:  
- High study → high score  
- Low study → low score  
Covariance > 0 (positive relationship).  

If X = temperature, Y = demand for heaters:  
- High temp → low demand  
- Low temp → high demand  
Covariance < 0 (negative relationship).

---

### Geometric view

Covariance is like the **average alignment of deviations** from their means:
- When both deviations have the same sign → contributes positive area.
- When signs differ → contributes negative area.
- Magnitude depends on scale of variables (units matter!).

---

## Covariance Matrix

**Definition**:  
For `d`-dimensional data vector X = (X1, X2, ..., Xd), the covariance matrix is:

!["Reference Image 7"](./problem_formulation_7.png)

Sample version:

!["Reference Image 8"](./problem_formulation_8.png)

---

### Structure

!["Reference Image 9"](./problem_formulation_9.png)

- Diagonal = variances (spread of each variable).  
- Off-diagonal = covariances (relationships between variables).  
- Symmetric **(Cov(Xi, Xj) = Cov(Xj, Xi))**
- Positive semi-definite (eigenvalues ≥ 0).  

Now what is the importance of covariance matrix:

Covariance matrix is a special matrix:

- Gives the spread of data on all axis because it has variance of every axis in it.
- Gives the relationship between two pair of axis (or variables). If `-ve` then one increase in one, decreases other and vice versa.

So covariance give complete knowledge of our data, gives spread as well as orientation of data.

---

### Example (2D data: height & weight)
If people’s height and weight increase together:

!["Reference Image 10"](./problem_formulation_10.png)

Cov(height, weight) > 0.

This is exactly the object PCA diagonalizes to find principal directions.

---

### Geometric view
- The covariance matrix defines the **shape of the data cloud**.  
- If you draw data points and fit an ellipse around them:
  - The ellipse’s axes are eigenvectors of the covariance matrix.
  - The lengths are proportional to the square roots of eigenvalues.  

So covariance matrix tells you how data is **oriented** and **spread** in space.

---

## Correlation

**Definition**:  
Correlation is the **normalized covariance** — removes units, so it lies between `[-1,1]`


!["Reference Image 11"](./problem_formulation_11.png)

where σx, σy are standard deviations.

---

### Intuition
- Corr = +1: perfect positive linear relation (points lie on upward-sloping line).  
- Corr = -1: perfect negative linear relation (downward-sloping line).  
- Corr = 0: no linear relation (but maybe nonlinear relation exists).  

---

### Example
- Study hours vs exam scores → Corr ≈ +0.9 (strong positive).  
- Temperature vs heater demand → Corr ≈ -0.8 (strong negative).  
- Shoe size vs exam score → Corr ≈ 0 (no relation).  

---

### Covariance vs Correlation
- **Covariance**: scale-dependent (depends on units, can be large).  
- **Correlation**: unitless, always in `[-1,1]`, easier for comparison.  
- In PCA:
  - Use **covariance matrix** if features are on comparable scales.  
  - Use **correlation matrix** if features are in different units (e.g., kg vs cm vs $).  

After that another important concept used in PCA is eigenvalues and eigenvectors.

## Eigenvectors

### Definition

!["Eigenvectors"](./eigenvectors.png)

### Intuition

- Most vectors change direction when multiplied by a matrix.
- But some “special” vectors don’t change direction — they are only stretched or squished.
- These are eigenvectors.
- The amount of stretching (positive, negative, or even shrinking) is the eigenvalue.

### Example (2D stretch)

!["Eigenvectors Example"](./eigenvector_example.png)

### Geometric Meaning

- Eigenvectors = directions that don’t rotate under the transformation.
- Eigenvalues = how much scaling (stretching/squishing) occurs along those directions.

So matrices act like: rotation + stretching. Eigenvectors show where stretching happens; eigenvalues show by how much.

## Eigendecomposition of covariance matrix

As the covariance matrix defines both the spread (variance), and the orientation (covariance) of our data. So, we would like to represent the covariance matrix with the vector points into the direction of largest spread of the data, and whose magnitude equals the spread (variance) in this direction.

So, the largest eigenvector of the covariance matrix always points into the direction of the largest variance of the data, and magnitude of this vector equals the corresponding eigenvalujjje. The second largest eigenvector is always orthognal to the largest eigenvector, and points into the direction of the second largest spread of the data.

**NOTE: N-D coordinate system give N eigenvectos and eigenvalues.**



## Step by step solution

!["Algorithm step by step"](./algorithms_steps.png)

## How to transform data?

Suppose we had features `f1`, `f2`, `f3`, `target` in our dataset, and we want to transform it to `1-D` like `PC1`, `target`.

Let our data has (1000, 3) shape and one feature as label so total (1000, 4). We have found `PC1` that is (1, 3). So to project or convert all data into `1-D` using `PC1` we will do this:

- As the `PC1` has (1, 3) dimensions and data has (1000, 3), we will take transpose of `PC1`, and it will be now (3, 1). Now we can multiple (1000, 3) and (3, 1) that is eventually be (1000, 1). So we have projected our whole data into `1-D` (Here actually we are taking individual point and taking `u^T.x`, which is projection).
- In short, we take dot product of our data points with the unit vectors transpose or Principal Components (PC1, PC2 ... PCN).

## Python Implementation

### Without Scikit-Learn

```python
# Create a dummy dataframe for demo
import numpy as np
import pandas as pd

np.random.seed(23) 

mu_vec1 = np.array([0,0,0])
cov_mat1 = np.array([[1,0,0],[0,1,0],[0,0,1]])
class1_sample = np.random.multivariate_normal(mu_vec1, cov_mat1, 20)

df = pd.DataFrame(class1_sample,columns=['feature1','feature2','feature3'])
df['target'] = 1

mu_vec2 = np.array([1,1,1])
cov_mat2 = np.array([[1,0,0],[0,1,0],[0,0,1]])
class2_sample = np.random.multivariate_normal(mu_vec2, cov_mat2, 20)

df1 = pd.DataFrame(class2_sample,columns=['feature1','feature2','feature3'])

df1['target'] = 0

df = df.append(df1,ignore_index=True)

df = df.sample(40)

# Plot a 3-D graph to visualize
import plotly.express as px
fig = px.scatter_3d(df, x=df['feature1'], y=df['feature2'], z=df['feature3'],
              color=df['target'].astype('str'))
fig.update_traces(marker=dict(size=12,
                              line=dict(width=2,
                                        color='DarkSlateGrey')),
                  selector=dict(mode='markers'))

fig.show()

# Step 1 - Apply standard scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df.iloc[:,0:3] = scaler.fit_transform(df.iloc[:,0:3])

# Step 2 - Find covariance matrix
covariance_matrix = np.cov([df.iloc[:,0],df.iloc[:,1],df.iloc[:,2]])
print('Covariance Matrix:\n', covariance_matrix)

# Step 3 - Find eigenvectors and eigenvalues
eigen_values, eigen_vectors = np.linalg.eig(covariance_matrix)

# Plot eigenvectors in 3-D space
%pylab inline

from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import proj3d
from matplotlib.patches import FancyArrowPatch


class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        FancyArrowPatch.__init__(self, (0,0), (0,0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def draw(self, renderer):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, renderer.M)
        self.set_positions((xs[0],ys[0]),(xs[1],ys[1]))
        FancyArrowPatch.draw(self, renderer)

fig = plt.figure(figsize=(7,7))
ax = fig.add_subplot(111, projection='3d')

ax.plot(df['feature1'], df['feature2'], df['feature3'], 'o', markersize=8, color='blue', alpha=0.2)
ax.plot([df['feature1'].mean()], [df['feature2'].mean()], [df['feature3'].mean()], 'o', markersize=10, color='red', alpha=0.5)
for v in eigen_vectors.T:
    a = Arrow3D([df['feature1'].mean(), v[0]], [df['feature2'].mean(), v[1]], [df['feature3'].mean(), v[2]], mutation_scale=20, lw=3, arrowstyle="-|>", color="r")
    ax.add_artist(a)
ax.set_xlabel('x_values')
ax.set_ylabel('y_values')
ax.set_zlabel('z_values')

plt.title('Eigenvectors')

plt.show()

# Select top 2 eigenvectors -> 3-D to 2-D
pc = eigen_vectors[0:2]

# Transform 3-D to 2-D
transformed_df = np.dot(df.iloc[:,0:3],pc.T)
new_df = pd.DataFrame(transformed_df,columns=['PC1','PC2'])
new_df['target'] = df['target'].values

# Plot PC1 and PC2 on 2-D
new_df['target'] = new_df['target'].astype('str')
fig = px.scatter(x=new_df['PC1'],
                 y=new_df['PC2'],
                 color=new_df['target'],
                 color_discrete_sequence=px.colors.qualitative.G10
                )

fig.update_traces(marker=dict(size=12,
                              line=dict(width=2,
                                        color='DarkSlateGrey')),
                  selector=dict(mode='markers'))
fig.show()
```
### With Skikit-Learn

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("train.csv")

# Split features (X) and target (y)
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Dimensionality reduction with PCA
pca = PCA(n_components=300)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# Model training
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

# Prediction
y_pred = knn.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"Accuracy: {accuracy:.2f}%")
```

## Visualization with PCA

### 2-D

```python
import plotly.express as px

# Transform to a 2-D coordinate system
pca = PCA(n_components=2)
X_train_trf = pca.fit_transform(X_train)
X_test_trf = pca.transform(X_test)

y_train_trf = y_train.astype(str)

# Plot the scatter plot
fig = px.scatter(
    x=X_train_trf[:, 0],
    y=X_train_trf[:, 1],
    color=y_train_trf,
    color_discrete_sequence=px.colors.qualitative.G10
    )
fig.show()
```

### 3-D

```python
import plotly.express as px

# Transform to a 2-D coordinate system
pca = PCA(n_components=3)
X_train_trf = pca.fit_transform(X_train)
X_test_trf = pca.transform(X_test)

y_train_trf = y_train.astype(str)

# Plot the scatter plot
fig = px.scatter_3d(
    df,
    x=X_train_trf[:, 0],
    y=X_train_trf[:, 1],
    z=X_train_trf[:, 2],
    color=y_train_trf,
    )
fig.update_layout(
    margin=dict(l=20, r=20, t=20, b=20)
)
fig.show()
```

## Explained Variance

- Explained variance of a principal component = the eigenvalue corresponding to that component.

If eigenvalues are:

`λ1​ >= λ2 ... >= λd`

then:

- Explained variance of PC1 = 𝜆1
- Explained variance of PC2 = 𝜆2
- … and so on.

**It tells us how much information (spread/variability) that component captures from the data.**

## Optimum number of PCs

As we know that if we are working with 784 dimensional space, and if we apply PCA on it we will get 784 principal components as:

`λ1​, λ2, ..., λ784`

- Here the `λ1` tells that how much this individual PC can explain variance of our original data. These value are not in percentages.

- Now to calculate the percent of variance each PC is holding of our original data we can do this:

`(λ1 / λ1​ + λ2 + ... + λ784) * 100`

- In total, we have to calculate `90%` of variance from these PCs. So, we will take those PCs, which add upto `90%` of variance.

We can get the explained variance using scikit-learn

```python
pca.explained_variance_ratio_
```

To sum all the variance ratio we can take cummulative sum:

```python
np.cumsum(pca.explained_variance_ratio_)
```
or

```python
n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1
print("Number of components explaining 90% variance:", n_components_90)
```

Draw a graph to see how much we PCs we should take that add upto `90%`:

```python
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.show()
```

## When PCA Does Not Work

### 1. Non-linear Relationships in Data

PCA is a **linear method** that assumes data structure can be captured by linear combinations of variables. If important patterns are **nonlinear** (e.g., circular, spiral, manifold-shaped data), PCA fails to capture the true underlying structure.

**Example:** Data points forming a **circle** have equal variance along any axis, but the real structure is nonlinear and cannot be properly reduced by PCA.

### 2. Data Dominated by Noise

PCA assumes that **directions of high variance equal informative structure**. However, when noise has high variance, PCA will incorrectly treat noise directions as important components rather than meaningful signal.

**Example:** Gene expression data with a few strong noise-driven outliers can dominate the principal components, masking the true biological signal.

### 3. Features on Different Scales (Units Mismatch)

PCA is highly sensitive to scale because variables with larger numerical ranges naturally dominate the variance calculations. Without proper **standardization (z-scoring)**, results become misleading and biased toward high-magnitude features.

**Example:** When mixing "height in cm" and "income in dollars," the income variable will dominate the principal components simply due to its larger numerical scale.

### 4. When Variance ≠ Information

PCA preserves directions of largest variance, but **variance is not always equal to importance** for your specific task. In supervised learning scenarios, the most discriminative features for classification may actually have relatively low variance.

**Example:** In fraud detection, fraudulent transactions may represent a small, low-variance subset of the data, but they are the most crucial information for the model.

### 5. Outliers

PCA is extremely sensitive to outliers because a few extreme points can dramatically change the eigenvectors. This happens because outliers artificially inflate variance measurements, causing the principal components to be pulled toward these extreme values.

**Example:** A single extreme income value in a dataset can shift the entire principal axis, misrepresenting the data's true structure.

### 6. Interpretability Issues

PCA produces **linear combinations of original features**, creating components that may be difficult to interpret when clear feature meaning is required for business or scientific understanding.

**Example:** In economic analysis, mixing "GDP growth" and "inflation" into a single principal component loses the clear, interpretable economic meaning of these distinct indicators.

### 7. Sparse or Categorical Data

PCA is specifically designed for **continuous numerical data**. For **categorical** or **sparse data** (such as text data or one-hot encoded features), PCA may not capture meaningful structural patterns effectively.

**Alternative methods:** Consider using SVD, t-SNE, UMAP, or factor analysis for these data types.

### 8. Non-Gaussian / Heavy-Tailed Data

PCA works optimally when data follows roughly **Gaussian distributions**. When distributions are heavily skewed or have fat tails, variance becomes a poor descriptor of the data's important characteristics.

**Example:** Financial returns often exhibit fat tails and extreme events. PCA applied to such data may miss critical tail risk information that could be vital for risk management.

### Quick Reference: When PCA Fails

- **Structure is nonlinear** → Use kernel PCA, t-SNE, or UMAP
- **Data has different scales** → Standardize features first
- **Noise dominates signal** → Apply denoising or use robust PCA
- **Outliers are present** → Use robust PCA or preprocessing techniques
- **Variance ≠ task-relevant information** → Consider supervised dimensionality reduction methods
- **Categorical or sparse data** → Use specialized dimensionality reduction methods appropriate for your data type