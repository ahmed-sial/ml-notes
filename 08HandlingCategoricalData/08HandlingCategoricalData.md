# Handling (Encoding) Categorical Data

## What is Categorical Data?

Categorical data, also known as nominal or ordinal data, is a type of data that consists of values that fall into distinct categories or groups. Unlike numerical data, which represents measurable quantities, categorical data represents qualitative or descriptive characteristics. It is crucial to understand categorical data when working with machine learning models, as most models require numerical inputs.

## Examples of Categorical Data

Categorical variables can be represented as strings or labels and have a finite number of possible values. Here are a few common examples:

- The city where a person lives (e.g., Delhi, Mumbai, Ahmedabad, Bangalore)
- The department a person works in (e.g., Finance, Human Resources, IT, Production)
- The highest degree a person has (e.g., High School, Diploma, Bachelor’s, Master’s, PhD)
- The grades of a student (e.g., A+, A, B+, B, B-)

## Types of Categorical Data

There are two main types of categorical data:

### 1. Ordinal Data

Ordinal data refers to categories that have an inherent order or ranking. When encoding ordinal data, it’s essential to retain the information about the order in which the categories are provided. For example, when considering the highest degree a person possesses, the degree level provides vital information about their qualification, which can be an important feature in determining their suitability for a job.

### 2. Nominal Data

Nominal data refers to categories that do not have an inherent order or ranking. When encoding nominal data, the presence or absence of a feature is considered, but the order is not relevant. For instance, when considering the city where a person lives, it’s important to retain the information about which city they live in, but there is no particular order or sequence among the cities (e.g., living in Delhi or Bangalore is equal).

---

By understanding the nature of categorical data and the distinction between ordinal and nominal data, data scientists and machine learning practitioners can make informed decisions about the appropriate encoding techniques to use, ensuring that the valuable information contained within categorical variables is effectively captured and utilized by their models.

For encoding categorical data, we have a python package category encoders. The following code helps you install easily.

```bash
$ pip install category_encoders
```

### Types of Encodings

#### 1. Identify Categorical Features:

First, look at your data and find the features that contain non-numerical values like text labels or categories (e.g., color, size, customer type). These are the features that need encoding.

#### 2. Choose an Encoding Technique:

There are different encoding methods, each with its pros and cons. Here’s a quick guide to some popular choices:
- One-Hot Encoding: Great for many categories, creates new binary features (1 for the category, 0 for others).
- Label Encoding: Simple, assigns a number to each category, but assumes order matters (which might not be true).
- Ordinal Encoding: Similar to label encoding, but only use it if categories have a natural order (like low, medium, high).

#### 3. Apply the Encoding:

Once you’ve chosen your technique, it’s time to apply it to your data. Many machine learning libraries have built-in functions for encoding.

For example, with one-hot encoding, you might create a new binary feature for each category in your original feature.

#### 4. Test and Refine (Optional):

In some cases, you might want to try different encoding techniques and see how they affect your machine learning model’s performance. This can help you find the best approach for your specific data.

## Label Encoding or Ordinal Encoding

We use this categorical data encoding technique when the categorical feature is ordinal. In this case, retaining the order is important. Hence encoding should reflect the sequence.

In Label encoding, each label is converted into an integer value.

**Note:**
- *Both ordinal and label encoding are performed on ordinal data but the main difference is that ordinal encoder is performed on all the normal categorical input columns whereas label encoding is applied on target column only.*
- *LabelEncoder is intended for the target, but you can use it on features if you know your model doesn’t care about order (like Decision Trees or Random Forests).*

```python
import category_encoders as ce
import pandas as pd
train_df=pd.DataFrame({'Degree':['High school','Masters','Diploma','Bachelors','Bachelors','Masters','Phd','High school','High school']})

# create object of Ordinalencoding and define the order
encoder= ce.OrdinalEncoder(cols=['Degree'],return_df=True,
                           mapping=[{'col':'Degree',
'mapping':{'None':0,'High school':1,'Diploma':2,'Bachelors':3,'Masters':4,'phd':5}}])
```

Fit and transform train data.

```python
df_train_transformed = encoder.fit_transform(train_df)
```

Scikit-Learn also has `OrdinalEncoder` class.

```python
from sklearn.preprocessing import OrdinalEncoder

# Provide the categories in array, an array for each categories and with proper order i.e. lowest to highest.
oe = OrdinalEncoder(categories=[['Poor', 'Average', 'Good'], ['School', 'UG', 'PG']])
oe.fit(X_train)
X_train = oe.transform(X_train)
```

Suppose we have dataset like this:
| Customer_ID | Service_Quality | Cleanliness | Food_Rating | Overall_Satisfaction |
| ----------- | --------------- | ----------- | ----------- | -------------------- |
| C001        | Excellent       | Good        | Average     | High                 |
| C002        | Poor            | Poor        | Poor        | Low                  |
| C003        | Good            | Excellent   | Good        | Medium               |
| C004        | Average         | Good        | Excellent   | High                 |
| C005        | Good            | Average     | Good        | Medium               |

For this the Ordinal Encoding will be:

```python
from sklearn.preprocessing import OrdinalEncoder
oe = OrdinalEncoder(categories=[["Poor", "Average","Good", "Excellent"], # Service_Quality
                                ["Poor", "Average","Good", "Excellent"], # Cleanliness
                                ["Poor", "Average","Good", "Excellent"], # Food_Rating
                                ["Low", "Medium", "High"]])              # Overall_Satisfaction
oe.fit(X_train.iloc[:, 1:])
X_train = oe.transform(X_train)
X_test = oe.transform(X_test)
```

So here we have to define the categories for all columns.

**Result:**

!["Label Encoding"](label_encoding.png)

Now let's demonstrate `LabelEncoder`.

```python
from sklearn.preprocessing import LabelEncoder

# there is no need for any parameters of label encoder
le = LabelEncoder()
le = fit(y_train)
y_train = le.transform(y_train)
y_test = le.transform(y_test)
```

| Feature                              | LabelEncoder                       | OrdinalEncoder                      |
| ------------------------------------ | ---------------------------------- | ----------------------------------- |
| Works on                             | 1D array (target or single column) | 2D array (multiple feature columns) |
| Can encode multiple columns at once? | ❌ No                               | ✅ Yes                               |
| Custom order                         | ❌ No                               | ✅ Yes                               |
| Typical usage                        | Target (y)                         | Feature (X)                         |


## One Hot Encoding

We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot categorical encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

These newly created binary features are known as Dummy variables. The number of dummy variables depends on the levels present in the categorical variable (i.e. *if there are 50 categories then the dummy variables' count will also be 50*). This might sound complicated. Let us take an example to understand this better. Suppose we have a dataset with a category animal, having different animals like Dog, Cat, Sheep, Cow, Lion. Now we have to one-hot encode this data.


!["One Hot Encoding"](one_hot_encoding.png)

After encoding, in the second table, we have dummy variables each representing a category in the feature Animal. Now for each category that is present, we have 1 in the column of that category and 0 for the others. Let’s see how to implement a one-hot encoding in python.

```python
import category_encoders as ce
import pandas as pd
data = pd.DataFrame({'City':[
'Delhi','Mumbai','Hydrabad','Chennai','Bangalore','Delhi','Hydrabad','Bangalore','Delhi'
]})

# Create object for one-hot encoding
encoder = ce.OneHotEncoder(cols='City',handle_unknown='return_nan',return_df=True,use_cat_names=True)

# Fit and transform Data
data_encoded = encoder.fit_transform(data)
data_encoded
```
**Result:**

!["One Hot Encoding"](one_hot_encoding_2.png)

### Dummy Variable Trap

Generally, after One Hot Encoding (OHE) we remove any one dummy variable, so if there are `n` dummy variables, we will keep only `n-1`.

**Why?**

In ML, there is a concept of multi-collinearity, which basically means that our input variable have some mathematical relation with each other. If yes, then our input variables are dependent on each other, which is a bad thing and should not happen. Our input variables should be independent (*that's why they are called independent variables*).

In above example of animal categories, there exists a relation between all columns, i.e. adding each row is equal to 1. This will become headache when working with linear models, like *Logistic Regression* or *Linear Regression*.

To solve this we will remove the first column (*generally the first column is removed*), and still classification of categories is possible and correct.

After removing the first column, i.e. `Dog` in this case.

| Index | Cat | Sheep | Lion | Horse |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 0 | 0 |
| 2 | 0 | 1 | 0 | 0 |
| 3 | 0 | 0 | 0 | 1 |
| 4 | 0 | 0 | 1 | 0 |

Now, if we look at the first row all the columns are `0`, so how will we know which category is it. As all the columns are zero, then category to whom it will belong will be one that is not present here, i.e. `Dog`.

The problem of mulit-collinearity is caused by dummy variables, that is why is is called dummy variable trap.

### OHE using most frequent variables

Let's understand this with an example.

Suppose we have a dataset of cars consisting of following variables.

| Index | Brand | KM_Driven | Fuel | Price |
|:---:|:---:|:---:|:---:|:---:|
| 0 | Honda | 140,000 | Petrol | 158,000

There is variable named `Brand` which is a **nominal categorical** type of data (*there is comparison between brands in real world but we can't do this is machine learning that's why we consider `Brand` as nominal categorical.*). Now, suppose there are 100 different categories of brand in our dataset, so as a result 100 different (dummy) variables will be created after OHE, which results in increase in dimensions also known as **curse of dimensionality**.

To solve this problem, we will keep the most frequent categories as it is but transform the less occurring categories to completely new category, e.g. `others`.

So if we have `100` categories, in which `50` are Honda, `40` are Suzuki, `5` are Mercedes, `1` is Toyota, `1` is Hyundai, `1` is Kia, `1` is MG, `1` is Changan. Then following categores will be created.

| Index | Honda | Suzuki | Mercedes | Others |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 0 | 1 | 0 | 0 |

The `Others` will comprise of Toyota, Hyundai, Kia, MG and Changan.

When reducing categories for OHE, there are two common strategies:

#### 1. Fixed "Top-K categores"
- Pick the top **K most frequent categories** (say, top 3).
- Merge the rest into `Others`.
- Example:
    - If `K=3` keep `Honda, Suzuki, Mercedes` → everything else → `Others`.
- **Problem:** choice of **K** is arbitrary — what if the dataset size changes?

#### 2. Frequency Threshold (better)
- Instead of choosing **K**, we use a minimum frequency or percentage cutoff.
- Keep only categories that appear in at least a certain percentage of rows.
- Merge all others into `Others`.

**Example:**

Supose we have 100 rows in dataset and counts:

| Brand    | Count | Percentage |
| -------- | ----- | ---------- |
| Honda    | 50    | 50%        |
| Suzuki   | 40    | 40%        |
| Mercedes | 5     | 5%         |
| Toyota   | 1     | 1%         |
| Hyundai  | 1     | 1%         |
| Kia      | 1     | 1%         |
| MG       | 1     | 1%         |
| Changan  | 1     | 1%         |

---

**Case A: Threshold = 5%**
- Keep brands appearing in ≥5% of rows → `Honda (50%)`, `Suzuki (40%)`, `Mercedes (5%)`.
- Group all others → `Others`

Final categories → `Honda`, `Suzuki`, `Mercedes`, `Others`.

**Case B: Threshold = 10%**
- Keep only `Honda (50%)` and `Suzuki (40%)`.
- Merge `Mercedes (5%)` + others into `Others`.

Final categories → `Honda`, `Suzuki`, `Others`.

**Case C: Threshold = 1%**
- Keep **all brands**, because even the smallest (Toyota, Hyundai, etc.) appear at least 1%.
- No reduction happens here.

### Python Implementation

We are going to use the car's dataset that looks like this:

| Brand    | KM_Driven | Fuel | Owner
| --- | --- | --- | --- |
| Honda    | 80,000    | Petrol       | First Owner |
| Suzuki | 10,000    | Diesel | Second Owner |

#### 1. OHE using pandas

```python
import numpy as np
import pandas as pd

pd.get_dummies(df, columns=["fuel", "owner"])
```

#### 2. K-1 OHE

```python
import numpy as np
import pandas as pd

pd.get_dummies(df, columns=["fuel", "owner"], drop_first=True)
```

The problem with `Pandas` One Hot Encoding is that is does not remember the positioning of dummy variables. It will give a new result every time we run it. So, in machine learning projects we generally use `Scikit-Learn`'s `OneHotEncoder` class.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

# ------------------------------
# 1️⃣ Example dataset
# ------------------------------
df = pd.DataFrame({
    "brand": [1, 2, 3, 4, 5, 6],
    "km_driven": [50000, 40000, 30000, 60000, 45000, 35000],
    "fuel": ["Petrol", "Diesel", "Petrol", "Diesel", "CNG", "Petrol"],
    "owner": ["First", "Second", "First", "Third", "First", "Second"],
    "price": [200000, 250000, 300000, 180000, 220000, 310000]
})

# Split dataset
X = df.drop(columns=["price"])
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ------------------------------
# 2️⃣ OneHotEncode categorical columns
# ------------------------------
categorical_cols = ["fuel", "owner"]
numeric_cols = ["brand", "km_driven"]

# Create encoder (Use handle_unknown="ignore" to safely transform test data containing unseen categories.)
ohe = OneHotEncoder(drop="first", dtype=np.int32, handle_unknown="ignore")

# Fit only on training data
X_train_ohe = ohe.fit_transform(X_train[categorical_cols]).toarray()
X_test_ohe = ohe.transform(X_test[categorical_cols]).toarray()

# Get column names
ohe_columns = ohe.get_feature_names_out(categorical_cols)

# ------------------------------
# 3️⃣ Rebuild train/test DataFrames with labels
# ------------------------------
X_train_final = pd.DataFrame(
    np.hstack((X_train[numeric_cols].values, X_train_ohe)),
    columns=numeric_cols + list(ohe_columns),
    index=X_train.index  # keep original indices
)

X_test_final = pd.DataFrame(
    np.hstack((X_test[numeric_cols].values, X_test_ohe)),
    columns=numeric_cols + list(ohe_columns),
    index=X_test.index
)

# ------------------------------
# 4️⃣ Verify results
# ------------------------------
print("✅ X_train_final:\n", X_train_final, "\n")
print("✅ X_test_final:\n", X_test_final)

```
#### 3. OHE using threshold strategy

```python
import numpy as np
import pandas as pd

counts = df["brand"].value_counts()
df["brand"].nunique() # give the unique no. of categories
threshold = 100

repl = counts[counts <= threshold].index # gives the index of all categories less than threshold

pd.get_dummies(df["brand"].replace(repl, "others"))
```
**NOTE:**

When using any encoder, always:
- Fit the encoder on training data only
- Transform test data using the same fitted encoder

Otherwise, your category mappings can get mismatched.