# Handling Missing Data

In data science and machine learning, dealing with missing values is a critical step to ensure accurate and reliable model predictions. This tutorial will guide you through the process of handling missing data, highlighting various imputation techniques to maintain data integrity. Additionally, we will explore how to do sentiment analysis in Python, showcasing practical examples and best practices. By the end of this tutorial, you will have a solid understanding of how to handle missing values and perform sentiment analysis using Python, ensuring robust data analysis and model performance. Also, in this article you will get clear understanding about the how to handle missing values in dataset with that by handle missing values you will able to refine the data. You by the end of this article get fully understandable how to handle missing data.

## What is missing value?

Missing data is defined as the values or data that is not stored (or not present) for some variable/s in the given dataset. Below is a sample of the missing data from the Titanic dataset. You can see the columns ‘Age’ and ‘Cabin’ have some missing values.

!["Missing Values Example"](./missing_values_example.png)

## How is a Missing Value Represented in a Dataset?

Missing values in a dataset can be represented in various ways, depending on the source of the data and the conventions used. Here are some common representations:

- **NaN (Not a Number)**: In many programming languages and data analysis tools, missing values are represented as NaN. This is the default for libraries like Pandas in Python.
- **NULL or None**: In databases and some programming languages, missing values are often represented as NULL or None. For instance, in SQL databases, a missing value is typically recorded as NULL.
- **Empty Strings**: Sometimes, missing values are denoted by empty strings (""). This is common in text-based data or CSV files where a field might be left blank.
- **Special Indicators**: Datasets might use specific indicators like -999, 9999, or other unlikely values to signify missing data. This is often seen in older datasets or specific industries where such conventions were established.
- **Blanks or Spaces**: In some cases, particularly in fixed-width text files, missing values might be represented by spaces or blank fields.

Understanding the representation of missing values in your dataset is crucial for proper data cleaning and preprocessing. Identifying and handling these missing values accurately ensures that your data analysis and machine learning models perform optimally.

## Why is Data Missing From the Dataset?

There can be multiple reasons why certain values are missing from the data. Reasons for the missing of data from the dataset affect the approach of handling missing data. So it’s necessary to understand why the data could be missing.

Some of the reasons are listed below:

- Past data might get corrupted due to improper maintenance.
- Observations are not recorded for certain fields due to some reasons. There might be a failure in recording the values due to human error.
- The user has not provided the values intentionally
- Item nonresponse: This means the participant refused to respond.

## Types of Missing Values

Understanding the types of missing values in datasets is crucial for effectively handling missing data and ensuring accurate analyses:

!["Missing Values Types"](./missing_values_types.png)

### Missing Completely At Random (MCAR)

MCAR occurs when the probability of data being missing is uniform across all observations. There is no relationship between the missingness of data and any other observed or unobserved data within the dataset. This type of missing data is purely random and lacks any discernible pattern.

**Example**: In a survey about library books, some overdue book values in the dataset are missing due to human error in recording.

### Missing At Random (MAR)

MAR data occurs when the probability of data being missing depends only on the observed data and not on the missing data itself. In other words, the missingness can be explained by variables for which you have complete information. There is a pattern in the missing values, but this pattern can be explained by other observed variables.

**Example**: In a survey, ‘Age’ values might be missing for those who did not disclose their ‘Gender’. Here, the missingness of ‘Age’ depends on ‘Gender’, but the missing ‘Age’ values are random among those who did not disclose their ‘Gender’.

### Missing Not At Random (MNAR)

MNAR occurs when the missingness of data is related to the unobserved data itself, which is not included in the dataset. This type of missing data has a specific pattern that cannot be explained by observed variables.

**Example**: In a survey about library books, people with more overdue books might be less likely to respond to the survey. Thus, the number of overdue books is missing and depends on the number of books overdue.

Understanding the type of missing data is crucial because it determines the appropriate strategy for handling missing values and ensuring the integrity of statistical analyses. Techniques such as handling missing values, how to handle missing values, how to fill missing values in dataset, and missing value imputation are essential for mitigating biases and ensuring robust results in certain scenarios.

## How to Handle Missing Data?

Missing data is a common headache in any field that deals with datasets. It can arise for various reasons, from human error during data collection to limitations of data gathering methods. Luckily, there are strategies to address missing data and minimize its impact on your analysis. Here are two main approaches:

- **Deletion**:
This involves removing rows or columns with missing values. This is a straightforward method, but it can be problematic if a significant portion of your data is missing. Discarding too much data can affect the reliability of your conclusions.
- **Imputation**: This replaces missing values with estimates. There are various imputation techniques, each with its strengths and weaknesses. Here are some common ones:
    - **Mean/Median/Mode Imputation**: Replace missing entries with the average (mean), middle value (median), or most frequent value (mode) of the corresponding column. This is a quick and easy approach, but it can introduce bias if the missing data is not randomly distributed.
    - **K-Nearest Neighbors (KNN Imputation)**: This method finds the closest data points (neighbors) based on available features and uses their values to estimate the missing value. KNN is useful when you have a lot of data and the missing values are scattered.
    - **Model-based Imputation**: This involves creating a statistical model to predict the missing values based on other features in the data. This can be a powerful technique, but it requires more expertise and can be computationally expensive.

## Why Do We Need to Care About Handling Missing Data?

It is important to handle the missing values appropriately.

- Many machine learning algorithms fail if the dataset contains missing values. However, algorithms like K-nearest and Naive Bayes support data with missing values.
- You may end up building a biased machine learning model, leading to incorrect results if the missing values are not handled properly.
- Missing data can lead to a lack of precision in the statistical analysis.

## Checking for Missing Values in Python

The first step in handling missing values is to carefully look at the complete data and find all the missing values. The following code shows the total number of missing values in each column. It also shows the total number of missing values in the entire data set.

```python
import pandas as pd
train_df = pd.read_csv("train.csv")
# Find the missing values from each column
print(train_df.isnull().sum())

# Find the total number of missing values from the entire dataset
train_df.isnull().sum().sum()
```
Before moving forward, there are two terms we need to understand:
- **Univariate Imputation**: Univariate imputation fills in missing values for a variable by using only the information from that same variable, treating each column independently. Common techniques include replacing missing data with the variable's mean, median, mode (most frequent value for categorical data), or a constant value. This simple approach is useful for basic missing data handling, though it doesn't consider relationships with other variables in the dataset. 

- **Multivariate Imputation**: Multivariate imputation is a technique for filling in missing data by considering the relationships and correlations between multiple variables in a dataset, rather than analyzing them in isolation. This approach leads to more accurate and plausible imputations than univariate methods (like mean imputation) because it leverages the interdependencies between features to predict missing values. A common method for multivariate imputation is Multivariate Imputation by Chained Equations (MICE), which iteratively imputes missing values for each variable based on the others in the dataset.

## Handling Missing Values (Univariate)

Now let's discuss the different approaches to handle missing values:

### 1. Deletion (a.k.a. Complete Case Analysis)

Generally, this approach is not recommended. It is one of the quick and dirty techniques one can use to deal with missing values. If the missing value is of the type Missing Not At Random (MNAR), then it should not be deleted.

If the missing value is of type Missing At Random (MAR) or Missing Completely At Random (MCAR) then it can be deleted (In the analysis, all cases with available data are utilized, while missing observations are assumed to be completely random (MCAR) and addressed through pairwise deletion.)

The disadvantage of this method is one might end up deleting some useful data from the dataset.

There are 2 ways one can delete the missing data values:

#### Deleting the entire row (listwise deletion)

If a row has many missing values, you can drop the entire row. If every row has some (column) value missing, you might end up deleting the whole data. The code to drop the entire row is as follows:

```python
df = train_df.dropna(axis=0) # axis=0 means rows-wise action
```

#### Deleting the entire column

If a certain column has many missing values, then you can choose to drop the entire column. The code to drop the entire column is as follows:

```python
df = train_df.drop(["column"],axis=1)
df.isnull().sum()
```

#### Assumptions of CCA

1. The main assumption of applying CCA is that if data is MCAR.

**Advantages**

- Easy to implement as no data manipulation is required.
- Preserves variable distribution (if data is MCAR, then the distribution of variables of the reduces dataset should match the distribution in original dataset). Here we have to check by various method i.e. by plotting graph or by calculation of ratio before and after applying CCA, and if there is not much difference then we can apply CCA.

**Disadvantages**

- It can exclude a large fraction of the original dataset (if missing data is abundant).
- Excluded observations could be informative for analysis (if data is missing at random).
- When using our model in production, the model will not know how to handle missing data.

#### When to use CCA?

- if data is MCAR
- if the data is MCAR, then how much percent to data is missing so we can apply CCA.
    - There is no general rule for it but generally it is `5%`. So, if the data is missing more than `5%` in a column, then no CCA applied.

#### Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Missing data 'percentage' column-wise
df.isnull().mean() * 100
```

Here we can select those columns that have missing data percetage less than `5%`.

Now, to extract those columns who have missing values less than `5%`.

```python
cols = [col for col in df.columns if df[col].isnull().mean() < 0.05 and df[col].isnull().mean() > 0]
```
Now, we can remove the missing data and also check the percentage of data remaining.

```python
len(df[cols].dropna()) / len(df)

# or to see percentage of removed data.
rem = len(df[cols].dropna()) / len(df)
print(100 - (rem * 100))
```

If we are satisfied with the percentage of remaining columns, we can drop the missing data rows as:

```python
new_df = df[cols].dropna()
```

**Note**:

*For numerical data, we should check the data distribution of data before applying CCA and after applying CCA by plotting distribution plot or PDF so that we can confirm that distribution of our data is same.*

**Distribution Plot**

```python
fig = plt.figure()
ax = fig.add_subplot(111)

# Original data, before CCA
old_df["column"].hist(bins=50, ax=ax, density=True, color="red")

# Data after CCA, the argument makes the color transparet, so we can see the overlay of the 2 distributions
new_df["column"].hist(bins=50, ax=ax, density=True, color="green", alpha=0.8)
plt.show()
```

**Density Plot**

```python
fig = plt.figure()
ax = fig.add_subplot(111)

# Before CCA
old_df["column"].plot.density(color="red")

# After CCA
new_df["column"].plot.density(color="green")
plt.show()
```
Up until now we have checked the distribution of data before and after CCA for **numerical columns**.

Now to check if the data's distribution is same before and after CCA for **categorical column**.

For categorical column, we have to ensure that the ratio of categories before and after CCA is same.

```python
temp = pd.concat([
    # Percentage of observations before CCA
    old_df["column"].value_counts() / len(df),

    # Percentage of observations after CCA
    new_df["column"].value_counts() / len(df)
], axis=1)

# Add column names
temp.columns = ["before", "after"]
```

### 2. Imputation

#### 1. Imputing Numerical Values

Following are the main techniques to handle numerical imputation:

##### Mean Imputation:

This is the most common method of imputing missing values of numeric columns. If there are outliers, then the mean will not be appropriate. In such cases, outliers need to be treated first.

##### Median Imputation:

The median is the middlemost value. It’s better to use the median value for imputation in the case of outliers.

**When to use mean and when to use median?**

- If the distribution is normal then mean *(but mean, median and mode will work the same way here)*.
- If the distribution in skewed, then median is best option.

**Advantage of mean/median imputation:**

- Simple and easy to use
- Will give good result if missing values are less than `5%`.

**Disadvantages of mean/median imputation:**

- Changes distribution shape.
- Outliers are introduced (those introduced outliers are not actually outliers, but the model assumes them outliers).
- The relationship of imputed column is changed somehow with rest of the columns which is, in other terms called changes in covariance or correlation.

**When to use mean/median imputatin:**
- When data is MCAR
- Data is missing less than `5%`.

**Python Implementation:**

**Using pandas:**

```python
# Impute by mean
df["column"] = df["column"].fillna(df["column"].mean())

# Impute by median
df["column"] = df["column"].fillna(df["column"].median())
```
**Using Scikit-Learn:**

```python
# Create SimpleImputer objects
imp1 = SimpleImputer(strategy="median")
imp2 = SimpleImputer(strategy="mean")

# Create ColumnTransformer object
trf = ColumnTransformer([
    ("mean", imp1, ["col1"]),
    ("median", imp2, ["col2"])
], remainder="passthrough")

# Fit the transformer
trf.fit_tranform(X_train)
trf.transform(X_test)
```

Now, after imputing we should check some things in our new imputed data.

- **Variance:**
Generally, when we do mean/median imputation, the variance shrinks because our maximum values are shifted towards mean, so as a result the variance is reduced. So, the variance will shrink definitely but the thing that we have to keep in mind is that the changes should not be big. 

**Note**: *If more missing values, then mean/median imputation will have large variance reduction, which is not good, it can make our data noisy.*

```python
print("Variance before: ", df["without_imp_col"].var())

print("Variance after (mean): ", df["with_imp_col_mean"].var())

print("Variance after (median): ", df["with_imp_col_median"].var())
```
- **Distribution:**
Check for change in the distribution by plotting graph. If the change in the imputed and non-imputed are not much then it is fine.

- **Covariance and Correlation:**
Check for covariance and correlation of non-imputed column with other columns, and compare it with imputed columns' covariance and correlation with other columns. If the changes are not huge, then we are good to go.
    - **Covariance Vs Correlation:** Covariance indicates the direction of a linear relationship (whether variables move together or in opposite directions), while correlation provides a standardized measure of both the strength and direction of this relationship, ranging from -1 to +1. Key differences include that covariance is scale-dependent and has units, whereas correlation is unitless, standardized, and not affected by scaling, making it better for comparing relationships across different datasets. 

- **Outliers:** Plot `boxplot` to check the outliers between imputed and not-imputed columns. *(Mostly, the IQR shrinks and outliers are introduced)*.

#### Arbitrary Imputation:

If you can make an educated guess about the missing value, then you can replace it with some arbitrary value using the following code.

Mostly, this technique is used in categorical impuatation *(replace the missing values with keyword like* `missing`*)*, but we can use it in numerical imputation also. Often, we imputed the value with value that is not already present and is completely different, like -1, 9999 etc.

Actually, the idea is that we want to create the difference between observations having data vs observations not having data.

**Note**: 
*This technique is used when we are sure the data is not **MCAR**.*

**Python Implementation:**

**Using pandas:**

```python
# Impute by arbitrary value 
df["column"] = df["column"].fillna(9999)
```
**Using Scikit-Learn:**

```python
# Create SimpleImputer objects
imp1 = SimpleImputer(strategy="constant", fill_value=-1)
imp2 = SimpleImputer(strategy="constant", fill_value=999)

# Create ColumnTransformer object
trf = ColumnTransformer([
    ("mean", imp1, ["col1"]),
    ("median", imp2, ["col2"])
], remainder="passthrough")

# Fit the transformer
trf.fit_tranform(X_train)
trf.transform(X_test)
```

**Advantages:**
- Easy to apply

**Disadvantages:**
- PDF is distorted.
- Variance is changed.
- Covariance and Correlation is changed.

#### End of Distribution Imputation:

End of Distribution imputation is extension of arbitrary value imputation. Generally, find the best arbitrary value is a difficult task. So, then comes end of distribution imputation in picture. Here, the values that are at the end of distribution are selected to fill in the missing values with.

There are two cases of it:

- If the data is normally distributed (bell-shaped curve), then we use the following formula to find the value for missing values:

    - `mean + 3σ` or `mean - 3σ`

    - *This is because after `3` standard deviations of data distribution there are outliers, so we fill missings values with these outliers.*

- If the data is skewed, the `IQR Proximity Rule` is used which is:
    - `Q1 - 1.5IQR`

    - `Q3 + 1.5IQR`

*Here again our goal is presenting missingness of our data to our model.*

**Note**:

*Use only when data is MAR (missing at random).*

**Advantages:**
- Easy to apply

**Disadvantages:**
- PDF is distorted.
- Variance is changed.
- Covariance and Correlation is changed.

### How to Impute Missing Values for Categorical Features?

There are two ways to impute missing values for categorical features as follows:

#### Impute the Most Frequent Value:

- Replacing missing values with most frequent value in the feature.

**Asumption:**

Should be applied when:

- Data should be missing less than `5%`.
- MCAR
- The most frequent value should have a distinct occurence that any other *(or the mode should come very frequent than others, in other words the most frequent value should dominate with large number)*.

**Advantage:**

- Easy to apply

**Disadvantage:**

- Changes data distribution

**Note:**

*If the data is missing in less amount, then the effect on distribution before and effect on distribution after imputation are generally the same.*

**Python Implementation:**

**Using pandas:**

```python
df["column"].fillna(df["column"].mode(), inplace=True)
```
**Using Scikit-Learn:**

```python
imp = SimpleImputer(strategy="most_frequent")

X_train = imp.fit_transform(X_train)
```

#### Impute with "Missing" value

- Create new category named `"missing"`, and replace the missing values with it.

**Asumptions:**

- If data is missing more than `5%`, then create a new category by name `"missing"`.
- Should be applied when not MCAR.

**Advantage:**

- Easy to apply

**Disadvantage:**

- Introduces random-ness in data, but generally works fine.

**Python Implementation:**

**Using pandas:**

```python
df["column"].fillna("missing", inplace=True)
```
**Using Scikit-Learn:**

```python
imp = SimpleImputer(strategy="constant", fill_value="missing")

X_train = imp.fit_transform(X_train)
```

**Note:**

*The most important thing to notice while imputing categorical data is that the PDF (or distribution) should not be much distorted.*

Now we will discuss an important and often used imputation technique, that is used for both numerical and categorical data.

### Random Imputation:

Random imputation is a data imputation technique that replaces missing values in a column, with randomly selected values from the original observed data within the same column or variable.

**Advantages:**

- Easy to apply (we can't apply it with scikit-learn, but can using pandas).
- One of the major benefit of this technique is that the distribution and variance of tha data remains almost intact as previous one unlike other imputation techniques, regardless of the `%` of `NA` values *(this benefit can help us in linear models, but not good for models like DecisionTrees because of the random-ness in data)*.

**Disadvantage:**

- The covariance of the column with other columns is effected due to random-ness in the data.
- Memory heavy for deployment, as we need to store the original training set to extract values from and replace the `NA` in coming observations.

**Python Implementation:**

```python
# Create a new column just for clearance and understanding
X_train["age_imputed"] = X_train["age"]
X_test["age_imputed"] = X_test["age"]

# Imputed with random values from that column
X_train["age_imputed"][X_train["age_imputed"].isnull()] = X_train["age"].dropna().sample(X_train["age"].isnull().sum()).values
```

- Now, we can plot the PDF to see the difference between non-imputed and imputed data, to confirm that there is not darastic changes between them.
- Also we can check the variance for differences.
- But the covariance is effected by this technique.
- Outliers remain the same but there can be small changes.
- For random imputation in categorical column, we should see the frequency of all categories before and after imputation. Here again, if huge changes then not good.

```python
# check the frequency of categorical columns
temp = pd.concat([
    X_train["col1"].value_counts() / len(X_train["col1"].dropna()),
    X_train["col1_imp"].value_counts() / len(X_train)
],
axis=1)
temp.columns = ["original", "imputed"]
```

- We can also plot PDFs of all the categories to see the changes in data.

Now, let's take a look on another imputation technique.

### Missing Indicator:

In machine learning, a missing indicator is a new binary (0 or 1) feature added to a dataset to explicitly signal the presence or absence of a missing value in an original feature. This helps the model distinguish between genuinely missing data and features that were imputed, potentially improving model performance, especially when missingness has an underlying pattern that the model can learn from.

This technique is not helpful all the time, but it is one of the techniques that you should try when our `accuracy` or `r2_score` is not improving.

**Python Implementation:**

```python
mi = MissingIndicator()

mi.fit(X_train)

# Create a new column indicating if the values are missing or not
X_train_missing = mi.transform(X_train)
X_test_missing = mi.transform(X_test)

X_train["age_na"] = X_train_missing
X_test["age_na"] = X_test_missing
```

Here `mi.features_` will give us column(s) having missing values in them.

We can also use the `SimpleImputer` class to add missing indicators.

```python
# Add the missing indicator column
si = SimpleImputer(add_indicator=True)
```

### How to automatically select best value for imputation?

Here we use a concept known as **GridSearchCV**.

GridSearchCV is a technique for finding the optimal parameter values from a given set of parameters in a grid. It's essentially a cross-validation technique. The model as well as the parameters must be entered. After extracting the best parameter values, predictions are made.

In short, the scikit-learn tries all combinations and give the best result back to us.

Now, let's take a look in the GridSearchCV with python implementation.

**Python Implementation:**

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('train.csv')

df.drop(columns=['PassengerId','Name','Ticket','Cabin'],inplace=True)

X = df.drop(columns=['Survived'])
y = df['Survived']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=2)

# For numerical columns
numerical_features = ['Age', 'Fare']
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# For categorical columns
categorical_features = ['Embarked', 'Sex']
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe',OneHotEncoder(handle_unknown='ignore'))
])

# Create a column transformer for both numerical and categorical
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Set the paramaters
param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    'preprocessor__cat__imputer__strategy': ['most_frequent', 'constant'],
    'classifier__C': [0.1, 1.0, 10, 100]
}

grid_search = GridSearchCV(clf, param_grid, cv=10)
grid_search.fit(X_train, y_train)

print(f"Best params:")
print(grid_search.best_params_)

print(f"Internal CV score: {grid_search.best_score_:.3f}")

cv_results = pd.DataFrame(grid_search.cv_results_)

cv_results = cv_results.sort_values("mean_test_score", ascending=False)

cv_results[['param_classifier__C','param_preprocessor__cat__imputer__strategy','param_preprocessor__num__imputer__strategy','mean_test_score']]
```

## Handling Missing Values (Multivariate)

### KNN Imputation:

- KNN Imputation is a method to fill in missing values in a dataset using the k nearest neighbors of the sample with missing data.
- Instead of just using the mean, median, or mode, KNN finds the most similar data points (neighbors) and uses them to estimate the missing value.
- Similarity is usually measured by distance (commonly Euclidean distance).

### How KNN Imputer Works

Suppose you have a dataset 𝑋 with missing values.

1. Choose `k`
    - You pick how many neighbors to consider (say `𝑘 = 5`).

2. Distance Calculation

    - For a row with a missing value (e.g., row i), compute the distance between this row and all other rows.

    - Distance = usually Euclidean distance:
    
    !["Euclidean Distance Formula"](./euclidean_formula.png)

- **Notice**: We only use non-missing features that are available in both rows when calculating distance.

3. Find Neighbors
    - Pick the `𝑘` closest rows (smallest distances).

4. Aggregate Neighbor Values
- If the missing feature is numerical:
    - By default: imputed as the mean of neighbors’ values.
    - Optionally: weighted mean (closer neighbors have higher weight).
- If the missing feature is categorical:
    - Imputed using mode (most frequent category among neighbors).

5. Repeat for All Missing Values
    - Each missing entry is treated independently.
    - The process is repeated until all NaNs are filled.

### Algorithm (Step-by-Step)

Given dataset 𝑋 with missing values:
1. Standardize features (optional but recommended, since distance is scale-sensitive).
2. For each row 𝑖 with missing value in column 𝑗:
    - Select all rows that have a non-missing value in column 𝑗
    - Compute distance between row 𝑖 and those rows (using other features where both rows have values).
    - Identify the top 𝑘 neighbors (lowest distances).
    - Impute 𝑋𝑖𝑗 as the mean (or weighted mean) of neighbors’ values in column 𝑗.
3. Return the completed dataset.

### Example

| ID | Height (cm) | Weight (kg) | Age |
| -- | ----------- | ----------- | --- |
| 1  | 170         | 65          | 25  |
| 2  | 165         | **NaN**     | 30  |
| 3  | 180         | 80          | 35  |
| 4  | 175         | 75          | 28  |

We want to impute Weight for ID=2.

**Step 1: Distance (ignoring Weight since missing)**

Compare (Height, Age) of ID=2 with others:

ID=1:
    
d = sqrt(165 - 170)^2 + (30 - 25)^2 = 7.07

ID=3:
    
d = sqrt(165 - 180)^2 + (30 - 35)^2 = 15.81

ID=4:
    
d = sqrt(165 - 175)^2 + (30 - 28)^2 = 10.20


**Step 2: Pick neighbors**

- If k = 2: Nearest neighbors = ID=1 (65 kg), ID=4 (75 kg).

**Step 3: Impute**

- Mean:
    - Weight = (65 + 75) / 2 = 70
- Weighted mean:
    - Weight = ((1/7.07 * 65) + (1/10.20 * 75)) / (1/7.07 + 1/10.20) = 69.1

### Edge Cases & Important Notes

1. **Scaling matters**
    - Features with larger ranges dominate distance (e.g., Age vs Income).
    - Usually apply StandardScaler or MinMaxScaler before KNN Imputation.
2. **Choice of k**
    - Small k = more variance (sensitive to noise).
    - Large k = more smoothing (can lose local structure).
    - Typical values: 3–10.
4. **Multiple Missing Values in a Row**
    - Distance is computed using the available features.
    - Missing values in other features do not break the process.
5. **Computational Cost**
    - For large datasets, computing pairwise distances is heavy (O(n²)).
    - Works best for small–medium datasets.


**In simple and layman terms:**

KNN ka basic concept is k aap apne neighbour ki tarah hote ho, and aap ka sara behaviour and characteristics would be similar to your neighbours.

So agar koi value missing hai, to aap us missing value ko us row ki value se fill karo ge, jo row sab se ziada similar hai us missing wali row se, or ye similarity nikalta hai; using euclidean distance.