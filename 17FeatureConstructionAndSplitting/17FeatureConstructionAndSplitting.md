# Feature Construction and Feature Splitting

## Feature Construction

**Definition:**
Feature construction is the process of creating new features from existing ones to better represent the underlying patterns in data. It’s a part of feature engineering and helps the model capture relationships that raw features might miss.

**Examples:**
- **Mathematical combinations:**
    - From `height` and `weight`, construct `BMI = weight / (height²)`.
- **Domain-specific features:**
    - From a `date`, extract day of week, month, or whether it’s a holiday.
- **Text processing:**
    - From raw text, construct features like TF-IDF scores, n-grams, or sentiment scores.
- **Polynomial features:**
    - Creating `x²`, `x*y`, `√x` etc., from existing variables to capture non-linear relationships.

**Goal:** Make data more informative for the model.

**Python Implementation**

```python
df = pd.read_csv('train.csv')[['Age','Pclass','SibSp','Parch','Survived']]

df.dropna(inplace=True)

X = df.iloc[:,0:4]
y = df.iloc[:,-1]

X['Family_size'] = X['SibSp'] + X['Parch'] + 1

def myfunc(num):
    if num == 1:
        #alone
        return 0
    elif num >1 and num <=4:
        # small family
        return 1
    else:
        # large family
        return 2

X['Family_type'] = X['Family_size'].apply(myfunc)

X.drop(columns=['SibSp','Parch','Family_size'],inplace=True)
```

## Feature Splitting

**Definition:**
Feature splitting is the process of dividing a feature into multiple sub-features so that the model can learn more fine-grained patterns. This often happens when dealing with categorical, textual, or composite features.

**Examples:**

- **Splitting categorical features:**
    - Splitting a multi-category feature into one-hot encoded binary features.
    - Example: `color = {red, green, blue}` → `color_red`, `color_green`, `color_blue`.

- **Splitting text fields:**
    - From `"FirstName LastName"`, split into `FirstName` and `LastName`.

- **Splitting time data:**
    - From `2025-09-05 23:10:00`, split into `year`, `month`, `day`, `hour`.

- **Decision trees context:**
    - In decision trees, “feature splitting” also refers to the algorithm choosing a feature and a threshold to split the data at a node.
Example: Splitting on `age <= 30` vs `age > 30`.

**Goal:** Break down complex features into simpler ones or partition data effectively.

**Python Implementation**

```python
df = pd.read_csv('train.csv')

# Split the features
df['Title'] = df['Name'].str.split(', ', expand=True)[1].str.split('.', expand=True)[0]
```
Now as we have split the features, we can do analysis on it and find out about the data more. Like,

```python
# Get the survival rate based on the title
(df.groupby('Title').mean()['Survived']).sort_values(ascending=False)

# Create a new feature as martial status based on 'Title' feature
df['Is_Married'] = 0
df['Is_Married'].loc[df['Title'] == 'Mrs'] = 1
```