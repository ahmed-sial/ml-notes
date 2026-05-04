# K-Nearest Neighbors (KNN) - Complete Reference Guide

## 1. Introduction

K-Nearest Neighbors (KNN) is a non-parametric, instance-based supervised learning algorithm used for both classification and regression tasks. It operates on the principle that similar data points exist in close proximity within the feature space.

### Key Characteristics
- **Lazy Learning**: KNN doesn't build a model during training; it memorizes the training dataset
- **Non-parametric**: Makes no assumptions about underlying data distribution
- **Instance-based**: Predictions are based on stored training instances
- **Supervised**: Requires labeled training data

## 2. Fundamental Concepts

### 2.1 Core Principle
KNN assumes that similar things exist in close proximity. The algorithm classifies or predicts values for a new data point based on how closely it resembles points in the training set.

### 2.2 Feature Space
Data points are represented as vectors in an n-dimensional feature space, where n is the number of features. The "closeness" between points is measured using distance metrics.

### 2.3 Decision Boundary
KNN creates non-linear decision boundaries that can be highly irregular, adapting to the local structure of the data.

## 3. Algorithm Mechanics

### 3.1 Training Phase
1. Store all training data points and their labels
2. No actual computation or model building occurs
3. May optionally build spatial indexing structures for efficiency

### 3.2 Prediction Phase (Classification)
1. **Calculate distances**: Compute distance from the query point to all training points
2. **Find neighbors**: Identify the K nearest training points
3. **Vote**: For classification, assign the most common class among the K neighbors
4. **Return prediction**: Output the majority class

### 3.3 Prediction Phase (Regression)
1. **Calculate distances**: Same as classification
2. **Find neighbors**: Identify the K nearest training points
3. **Aggregate**: Calculate the mean (or weighted mean) of neighbor values
4. **Return prediction**: Output the aggregated value

### 3.4 Mathematical Formulation

**Classification**:
```
ŷ = mode({y₁, y₂, ..., yₖ})
```
Where yᵢ are the labels of the K nearest neighbors.

**Regression**:
```
ŷ = (1/K) Σᵢ₌₁ᴷ yᵢ
```
Or weighted:
```
ŷ = Σᵢ₌₁ᴷ (wᵢ × yᵢ) / Σᵢ₌₁ᴷ wᵢ
```
Where wᵢ = 1/d(x, xᵢ)² and d is the distance function.

## 4. Distance Metrics

### 4.1 Euclidean Distance (L2 Norm)
Most commonly used metric. Measures straight-line distance.

```
d(x, y) = √(Σᵢ₌₁ⁿ (xᵢ - yᵢ)²)
```

**Properties**:
- Sensitive to scale
- Works well for continuous features
- Assumes all features are equally important

### 4.2 Manhattan Distance (L1 Norm)
Also called City Block or Taxicab distance.

```
d(x, y) = Σᵢ₌₁ⁿ |xᵢ - yᵢ|
```

**Use cases**:
- High-dimensional data
- When features are on different scales
- Grid-like path constraints

### 4.3 Minkowski Distance
Generalization of Euclidean and Manhattan distances.

```
d(x, y) = (Σᵢ₌₁ⁿ |xᵢ - yᵢ|ᵖ)^(1/p)
```

- p = 1: Manhattan distance
- p = 2: Euclidean distance
- p = ∞: Chebyshev distance

### 4.4 Chebyshev Distance
Maximum difference along any coordinate dimension.

```
d(x, y) = maxᵢ |xᵢ - yᵢ|
```

### 4.5 Cosine Similarity
Measures angle between vectors; useful for high-dimensional data.

```
similarity(x, y) = (x · y) / (||x|| × ||y||)
distance(x, y) = 1 - similarity(x, y)
```

**Use cases**:
- Text classification
- Document similarity
- When magnitude is less important than direction

### 4.6 Hamming Distance
For categorical variables; counts number of positions where values differ.

```
d(x, y) = Σᵢ₌₁ⁿ (xᵢ ≠ yᵢ)
```

### 4.7 Mahalanobis Distance
Accounts for correlation between features.

```
d(x, y) = √((x - y)ᵀ S⁻¹ (x - y))
```

Where S is the covariance matrix.

**Advantages**:
- Scale-invariant
- Accounts for correlations
- Useful when features have different variances

## 5. Choosing K

### 5.1 Impact of K Value

**Small K (e.g., K=1)**:
- More sensitive to noise
- Complex decision boundaries
- Low bias, high variance
- Prone to overfitting

**Large K**:
- Smoother decision boundaries
- More robust to noise
- High bias, low variance
- May underfit

### 5.2 Selection Methods

**Cross-Validation**:
- Use k-fold cross-validation
- Test multiple K values
- Select K with best validation performance

**Rule of Thumb**:
- K = √n (where n is number of training samples)
- Use odd K for binary classification to avoid ties

**Elbow Method**:
- Plot error rate vs. K
- Look for the "elbow" where improvement diminishes

**Domain Knowledge**:
- Consider expected cluster sizes
- Account for class imbalance

### 5.3 Odd vs. Even K
- For binary classification, use odd K to avoid ties
- For multi-class problems, ties can still occur
- Implement tie-breaking strategies when needed

## 6. Implementation Details

### 6.1 Data Preprocessing

**Feature Scaling**:
Essential because distance metrics are sensitive to scale.

- **Standardization (Z-score normalization)**:
  ```
  x' = (x - μ) / σ
  ```

- **Min-Max Normalization**:
  ```
  x' = (x - min) / (max - min)
  ```

**Handling Missing Values**:
- Imputation (mean, median, mode)
- KNN-based imputation
- Remove samples with missing values

**Feature Selection**:
- Remove irrelevant features
- Use dimensionality reduction (PCA, LDA)
- Feature importance analysis

### 6.2 Handling Categorical Variables

**One-Hot Encoding**:
Convert categorical variables to binary vectors.

**Label Encoding**:
For ordinal categories only.

**Custom Distance Functions**:
Combine different distance metrics for mixed data types.

### 6.3 Weighting Schemes

**Uniform Weighting**:
All neighbors have equal vote.

**Distance Weighting**:
Closer neighbors have more influence.
```
weight = 1 / distance²
```

**Kernel Functions**:
- Gaussian kernel
- Triangular kernel
- Epanechnikov kernel

## 7. Variations and Extensions

### 7.1 Weighted KNN
Assigns weights based on distance, giving closer neighbors more influence in the prediction.

### 7.2 KNN with Different Distance Metrics
Adaptively choose distance metric based on data type or feature characteristics.

### 7.3 Ball Tree Algorithm
Spatial data structure that groups nearby points in nested hyperspheres.

**Time Complexity**:
- Construction: O(n log n)
- Query: O(log n) on average

**Best for**:
- Low to medium dimensions (d < 20)
- Euclidean or similar metrics

### 7.4 KD-Tree Algorithm
Binary tree structure partitioning space along coordinate axes.

**Time Complexity**:
- Construction: O(n log n)
- Query: O(log n) for low dimensions

**Best for**:
- Low dimensions (d < 10)
- Works well with Euclidean distance

**Limitations**:
- Degrades to O(n) in high dimensions (curse of dimensionality)

### 7.5 Locality-Sensitive Hashing (LSH)
Approximate nearest neighbor search using hash functions.

**Advantages**:
- Sublinear query time
- Works in high dimensions
- Probabilistic guarantees

### 7.6 Condensed Nearest Neighbor (CNN)
Reduces training set size by removing redundant points while maintaining decision boundaries.

### 7.7 Edited Nearest Neighbor (ENN)
Removes noisy points from training data to improve classification accuracy.

### 7.8 Radius Neighbors
Instead of K nearest neighbors, finds all neighbors within a fixed radius.

### 7.9 K-Nearest Centroid
Uses centroids of classes instead of individual points.

## 8. Advantages and Disadvantages

### 8.1 Advantages

1. **Simple and Intuitive**: Easy to understand and implement
2. **No Training Phase**: No time spent building a model
3. **Non-parametric**: Makes no assumptions about data distribution
4. **Naturally Handles Multi-class**: Works with any number of classes
5. **Versatile**: Works for both classification and regression
6. **Adapts to Data**: Decision boundaries adapt to local data structure
7. **Online Learning**: Can easily add new training data
8. **Probabilistic Predictions**: Can provide class probabilities

### 8.2 Disadvantages

1. **Computationally Expensive**: O(n) prediction time for naive implementation
2. **Memory Intensive**: Must store entire training dataset
3. **Sensitive to Irrelevant Features**: Performance degrades with high dimensions
4. **Requires Feature Scaling**: Distance metrics sensitive to scale
5. **Curse of Dimensionality**: Performance degrades in high-dimensional spaces
6. **Imbalanced Data**: Majority class can dominate predictions
7. **Choosing K**: Optimal K value not always obvious
8. **Slow Prediction**: Especially with large datasets
9. **Sensitive to Noise**: Outliers can significantly impact predictions
10. **Missing Values**: Cannot handle missing values directly

## 9. Applications

### 9.1 Classification Tasks

**Image Recognition**:
- Handwritten digit recognition
- Facial recognition
- Object classification

**Medical Diagnosis**:
- Disease prediction
- Patient classification
- Treatment recommendation

**Text Classification**:
- Spam detection
- Sentiment analysis
- Document categorization

**Credit Scoring**:
- Loan default prediction
- Credit risk assessment

### 9.2 Regression Tasks

**Housing Price Prediction**:
Based on property features and neighborhood data.

**Stock Price Prediction**:
Using historical patterns and similar market conditions.

**Weather Forecasting**:
Predicting temperature or precipitation based on historical patterns.

### 9.3 Recommendation Systems

**Collaborative Filtering**:
- Finding similar users or items
- Product recommendations
- Content recommendations

### 9.4 Pattern Recognition

**Anomaly Detection**:
Points far from their nearest neighbors may be anomalies.

**Time Series Analysis**:
Finding similar patterns in historical data.

### 9.5 Other Applications

- Gene expression analysis
- Protein structure prediction
- Handwriting recognition
- Customer segmentation
- Quality assessment

## 10. Performance Optimization

### 10.1 Spatial Indexing Structures

**KD-Trees**:
Best for low-dimensional data (d < 10).

**Ball Trees**:
Better for medium dimensions (d < 20).

**Cover Trees**:
Good for high-dimensional data with intrinsic low dimensionality.

### 10.2 Approximate Nearest Neighbors

**Locality-Sensitive Hashing (LSH)**:
Trade accuracy for speed in high dimensions.

**ANNOY (Approximate Nearest Neighbors Oh Yeah)**:
Uses random projection trees.

**HNSW (Hierarchical Navigable Small World)**:
Graph-based approach with excellent performance.

### 10.3 Dimensionality Reduction

**Principal Component Analysis (PCA)**:
Reduce features while preserving variance.

**t-SNE or UMAP**:
For visualization and preprocessing.

**Feature Selection**:
Remove irrelevant or redundant features.

### 10.4 Parallel Processing

**Multi-threading**:
Parallelize distance calculations.

**GPU Acceleration**:
Use CUDA or similar for massive parallelization.

**Distributed Computing**:
Split dataset across multiple machines.

### 10.5 Data Reduction Techniques

**Prototype Selection**:
- CNN (Condensed Nearest Neighbor)
- ENN (Edited Nearest Neighbor)
- DROP algorithms

**Data Sampling**:
Use representative subset for large datasets.

## 11. Practical Considerations

### 11.1 Handling Imbalanced Data

**Techniques**:
- Use weighted KNN (assign weights to classes)
- Oversample minority class (SMOTE)
- Undersample majority class
- Adjust K value for different classes
- Use distance-weighted voting

### 11.2 Cross-Validation Strategy

**Leave-One-Out Cross-Validation (LOOCV)**:
Especially useful for small datasets.

**K-Fold Cross-Validation**:
Standard approach for K selection.

**Stratified K-Fold**:
Maintains class distribution in each fold.

### 11.3 Dealing with High Dimensions

**Curse of Dimensionality**:
In high dimensions, all points become approximately equidistant.

**Solutions**:
- Feature selection/engineering
- Dimensionality reduction (PCA, LDA)
- Use distance metrics suited for high dimensions (cosine similarity)
- Increase sample size
- Use approximate methods

### 11.4 Handling Ties

**Strategies**:
- Use distance-weighted voting
- Reduce K by 1
- Use nearest single neighbor to break tie
- Random selection
- Assign to multiple classes (soft classification)

### 11.5 Time Complexity Analysis

**Naive Implementation**:
- Training: O(1) - just store data
- Prediction: O(n × d) - calculate all distances
- Space: O(n × d)

**With KD-Tree/Ball Tree**:
- Training: O(n log n)
- Prediction: O(log n) average, O(n) worst case
- Space: O(n × d)

Where n = number of samples, d = number of features.

### 11.6 Hyperparameter Tuning

**Key Hyperparameters**:
1. K (number of neighbors)
2. Distance metric
3. Weighting scheme
4. Algorithm (brute force, KD-tree, ball tree)
5. Leaf size (for tree algorithms)

**Tuning Approach**:
- Grid search with cross-validation
- Random search
- Bayesian optimization


## 12. Code Examples

### 12.1 Basic KNN Classification (Python - scikit-learn)

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Sample data
X = np.array([[1, 2], [2, 3], [3, 4], [6, 7], [7, 8], [8, 9]])
y = np.array([0, 0, 0, 1, 1, 1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train KNN classifier
knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn.fit(X_train_scaled, y_train)

# Make predictions
y_pred = knn.predict(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))

# Get probability predictions
y_proba = knn.predict_proba(X_test_scaled)
print("Class probabilities:", y_proba)
```

### 12.2 KNN Regression

```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Sample data
X_train = np.array([[1], [2], [3], [4], [5]])
y_train = np.array([2, 4, 6, 8, 10])
X_test = np.array([[1.5], [3.5]])

# Create and train KNN regressor
knn_reg = KNeighborsRegressor(n_neighbors=3, weights='distance')
knn_reg.fit(X_train, y_train)

# Predict
y_pred = knn_reg.predict(X_test)
print("Predictions:", y_pred)

# Evaluate on training data
y_train_pred = knn_reg.predict(X_train)
mse = mean_squared_error(y_train, y_train_pred)
r2 = r2_score(y_train, y_train_pred)
print(f"MSE: {mse:.2f}, R²: {r2:.2f}")
```

### 12.3 Finding Optimal K

```python
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

# Test different K values
k_range = range(1, 31)
k_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, 
                            cv=5, scoring='accuracy')
    k_scores.append(scores.mean())

# Plot results
plt.plot(k_range, k_scores)
plt.xlabel('K Value')
plt.ylabel('Cross-Validated Accuracy')
plt.title('KNN: Optimal K Selection')
plt.show()

# Find optimal K
optimal_k = k_range[np.argmax(k_scores)]
print(f"Optimal K: {optimal_k}")
```

### 12.4 Custom Distance Metric

```python
from sklearn.neighbors import KNeighborsClassifier

def custom_distance(x, y):
    """Custom Manhattan distance"""
    return np.sum(np.abs(x - y))

# Use custom metric
knn_custom = KNeighborsClassifier(
    n_neighbors=3, 
    metric=custom_distance
)
knn_custom.fit(X_train_scaled, y_train)
```

### 12.5 KNN with Different Algorithms

```python
# Compare different algorithms
algorithms = ['brute', 'ball_tree', 'kd_tree']

for algo in algorithms:
    knn = KNeighborsClassifier(
        n_neighbors=5, 
        algorithm=algo
    )
    knn.fit(X_train_scaled, y_train)
    score = knn.score(X_test_scaled, y_test)
    print(f"{algo}: {score:.4f}")
```

### 12.6 Weighted KNN

```python
# Uniform vs distance weighting
knn_uniform = KNeighborsClassifier(n_neighbors=5, weights='uniform')
knn_distance = KNeighborsClassifier(n_neighbors=5, weights='distance')

knn_uniform.fit(X_train_scaled, y_train)
knn_distance.fit(X_train_scaled, y_train)

print("Uniform weights accuracy:", 
      knn_uniform.score(X_test_scaled, y_test))
print("Distance weights accuracy:", 
      knn_distance.score(X_test_scaled, y_test))
```

### 12.7 KNN from Scratch (Basic Implementation)

```python
import numpy as np
from collections import Counter

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        
    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)
    
    def _predict(self, x):
        # Calculate distances
        distances = [self.euclidean_distance(x, x_train) 
                    for x_train in self.X_train]
        
        # Get K nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        
        # Return most common label
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

# Usage
knn_scratch = KNNClassifier(k=3)
knn_scratch.fit(X_train, y_train)
predictions = knn_scratch.predict(X_test)
print("Predictions:", predictions)
```

### 12.8 Radius Neighbors

```python
from sklearn.neighbors import RadiusNeighborsClassifier

# Find all neighbors within radius
radius_knn = RadiusNeighborsClassifier(radius=1.0)
radius_knn.fit(X_train_scaled, y_train)
predictions = radius_knn.predict(X_test_scaled)
```

### 12.9 GridSearchCV for Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}

# Create grid search
grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Fit grid search
grid_search.fit(X_train_scaled, y_train)

# Best parameters
print("Best parameters:", grid_search.best_params_)
print("Best score:", grid_search.best_score_)

# Use best estimator
best_knn = grid_search.best_estimator_
```

## Summary

K-Nearest Neighbors is a versatile, intuitive algorithm that serves as an excellent introduction to machine learning while remaining useful for many real-world applications. Its simplicity comes with trade-offs in computational efficiency and sensitivity to data characteristics. Success with KNN depends on:

1. Proper feature scaling and preprocessing
2. Appropriate choice of K and distance metric
3. Efficient implementation for large datasets
4. Understanding of data dimensionality and structure

Despite its limitations, KNN remains valuable in the machine learning toolkit, especially for problems with irregular decision boundaries, multi-modal distributions, or when model interpretability is important.