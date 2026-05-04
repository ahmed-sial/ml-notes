# Handling Mixed Data

Mixed data specifically refers to:
- `Numerical + Categorical` data present in **single column**.

The ways in which we can get mixed data are as follows:

## First Way

1. Suppose we have titanic dataset, in which the cabin's name are like

| Cabin |
| :---: |
| B5 |
| C53 |
| D2 |
| A5 |

So the solution to this is that we create two column that has categorical values and numerical values in each.

| Categorical_Cabin | Numerical_Cabin |
|:---:|:---:|
| B | 5 |
| C | 53 |
| D | 2 |
| A | 5 |

```python
df["cabin_num"] = df["cabin"].str.extract("(\d+)") # capture numerical part
df["cabin_cat"] = df["cabin"].str[0] # capture the first letter
```
## Second Way

2. The second way the data can be like this:

| Data |
| :---: |
| 7 |
| C |
| 2 |
| 9 |
| D |

So, solution to this is to create two column and fill the data like this:

| Categorical | Numerical |
|:---:|:---:|
| Nan | 7 |
| C | Nan |
| Nan | 2 |
| Nan | 9 |
| D | Nan |

We will fill the categorical data in categorical column and `Nan` in the corresponding column and vice versa.

```python
# extract numerical part
df["numerical"] = pd.to_numeric(df["number"], errors="coerce", downcast="integer")

# extract categorical part
df["categorical"] = pd.where(df["numerical"].isnull(), df["number"], np.nan)

```

