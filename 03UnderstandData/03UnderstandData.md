# Understanding Your Data

Here we will ask some of the basic questions that we have to ask from data after we get the data.

## Questions

### 1. How big is the data?

```python
df.shape
```
### 2. How does the data look like?

```python
df.head()
df.sample() // df.sample(10)
```
### 3. What is the meta-data of the columns?

```python
df.info()
```
### 4. Are there any missing values?

```python
df.isnull().sum()
```
### 5. How does the the data look like mathematically?

```python
df.describe()
```
### 6. Are there any duplicate values?

```python
df.duplicated().sum()
```
### 7. What is the correlation between columns?

A correlation between variables indicates that as one variable changes in value, the other variable tends to change in a specific direction. A correlation coefficient measures both the direction and the strength of this tendency to vary together.

- A positive correlation indicates that as one variable increases the other variable tends to increase.
- A correlation near zero indicates that as one variable increases, there is no tendency in the other variable to either increase or decrease.
- A negative correlation indicates that as one variable increases the other variable tends to decrease.

```python
df.corr(numeric_only=True)
df.corr()["column"]
```

`df.corr()` acutally gives a symmetric matrix. To avoid duplicate value:

```python
corr = df.corr(numeric_only=True)
lower_corr = corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
```

or get `corr` side by side:

```python
pairs = (
    corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
        .stack()
        .reset_index()
)
pairs.columns = ["Variable1", "Variable2", "Correlation"]

print(pairs)
```

### 8. What are columns in the dataset?

```python
df.columns
```

### 9. What are the datatypes in dataset?

```python
df.dtypes
df.dtypes[df.dtypes == "int64"]
```

### 10. What are the unique categories?

```python
df["column"].nunique()
```

### 11. What are the count of categories?

```python
df["column"].value_counts()
```

### 12. Check for percentage of missing data?

```python
missing = ((df.isnull().sum() / len(df)) * 100).round(2)
missing = missing[missing > 0.0]
print(missing)
```
### 13. Check the unique categories and samples count in them?

```python
df.groupby("type1").size()
```

### 14. Find the column name in the data's column? (or keyword in list of string)

```python
df.filter(like="keyword", axis=1).columns
#or
[col for col in df.columns if "keyword".lower() in col.lower()]
```
### 14. Rename a column in data?

```python
df.rename(columns={"old_col_name": "new_col_name"}, inplace=True)
```

### 15. Sort the data?

```python
df.sort_values(by="column_name", ascending=False, inplace=True)
```

### 16. Assign columns names if not given already?

```python
df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
```

### 17. Use only specific columns from data?

```python
df = pd.read_csv('data.csv', usecols=['col1', 'col2', 'col3'])
```
### 18. Change data type of column? (to reduce memory)

```python
df["Age"].astype(np.int32)

# or
df = df.astype({'Age': int, 'Salary': float})

#or
df = df.astype({col: np.int32 for col in df.select_dtypes(include=["int64"]).columns})

#or
df[df.select_dtypes(include=["int64"]).columns] = df.select_dtypes(include=["int64"]).astype(np.int32)
```

### 19. Standard Deviation

Standard deviation indicates the average amount of spread or variability in a data set, showing how much individual data points tend to deviate from the mean (average). A low standard deviation means data points are tightly clustered around the mean, indicating consistency. Conversely, a high standard deviation signifies that data points are more spread out, suggesting greater variability and less consistency.

For example, suppose a pizza restaurant measures its delivery time in minutes and has an SD of 5. In that case, the interpretation is that the typical delivery occurs 5 minutes before or after the mean time. 

Higher SD values signify that more data points are further away from the mean. In other words, extreme values occur more frequently.
```python
df["Age"].std()

#or
stds = df.std(numeric_only=True)
stds_positive = stds[stds > 0]

# or exclude specific columns
stds = df.std(numeric_only=True)
stds = stds.drop("age", errors="ignore")
stds_positive = stds[stds > 0]

# or exclude multiple columns
stds = df.std(numeric_only=True)
stds = stds.drop(["age", "id"], errors="ignore")
stds_positive = stds[stds > 0]
```

### 20. Plot standard deviation

```python
import seaborn as sns
import matplotlib.pyplot as plt

titanic = sns.load_dataset("titanic")

ages = titanic["age"].dropna()
import numpy as np

mean = ages.mean()
std = ages.std()

plt.figure(figsize=(8,5))
sns.histplot(ages, bins=30, kde=True, color="skyblue", edgecolor="black")

# Mark mean and ±std
plt.axvline(mean, color="red", linestyle="--", label=f"Mean = {mean:.2f}")
plt.axvline(mean+std, color="green", linestyle="--", label=f"Mean + 1 STD = {mean+std:.2f}")
plt.axvline(mean-std, color="orange", linestyle="--", label=f"Mean - 1 STD = {mean-std:.2f}")

plt.title("Age Distribution with Standard Deviation")
plt.legend()
plt.show()
```