# EDA using Bivariate & Multivariate Analysis

Analysis which is done using two columns or attributes is called bivariate analysis.
Analysis which is done using more than two columns or attributes is called multivariate analysis.

We will use four datasets for this purpose.
- Tips dataset
- Titanic dataset
- Flights dataset
- Iris dataset

In bivariate analysis, we will first see the datatypes of the columns, and then according to those we will do bivariate analysis.

## 1. Numerical - Numerical
### Bivariate Analysis
- #### Scatter Plot

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.scatterplot(x=tips["total_bill"], y=tips["tip"])
plt.show()
```
or if to see the density of data in scatter plot.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.scatterplot(x=tips["total_bill"], y=tips["tip"], alpha=0.2)
plt.show()
```
### Multivariate Analysis

- #### Scatter Plot (3 variables)

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.scatterplot(x=tips["total_bill"], y=tips["tip"], hue=tips["sex"])
plt.show()
```
Here the `hue` parameter is used to provide the third attribute.

- #### Scatter Plot (4 variables)

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.scatterplot(x=tips["total_bill"], y=tips["tip"], hue=tips["sex"], style=tips["smoker"])
plt.show()
```
Here the `smoker` parameter is used to provide the fourth attribute.

- #### Scatter Plot (5 variables)

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.scatterplot(x=tips["total_bill"], y=tips["tip"], hue=tips["sex"], style=tips["smoker"], size=tips["size"])
plt.show()
```
Here the `size` parameter is used to provide the fifth attribute.

Now if the number of variables increase beyond it we can use `facet grids` or `pairplot`.

- #### Facet Grids (Beyond 5)

Split into multiple small plots.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.relplot(x="total_bill", y="tip", hue="sex", col="time", row=tips["smoker"], data=tips)
plt.show()
```
- #### Pair Plot (Beyond 5)

For all pairwise relationships

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.pairplot(tips, hue="sex")
plt.show()
```

## 2. Numerical - Categorical

### Bivariate Analysis

- #### Bar Plot

Barplots are used to display and compare categorical data visually, where the length or height of bars represents a numerical value, making it easy to compare quantities across different groups or to show trends over time.

We generally place categorical data on `x-axis` and numerical data on `y-axis`.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.barplot(x=titanic["Pclass"], y=titanic["Age"], hue=titanic["Pclass"], palette="Set2") # palette is used to show beautiful colors only
plt.show()
```
Here `hue="Pclass"` tells Seaborn to color by passenger class. We mostly use `hue` parameter for the categorical column.

- #### Box Plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x=titanic["Sex"], y=titanic["Age"], hue=titanic["Sex"])
plt.show()
```
- #### Distribution Plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.displot(data=df, x="Age", hue="Survived", kde=True, bins=30, multiple="layer")
plt.show()
```
But if we want PDF of survived vs not-survived we can do this.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.kdeplot(df[df["Survived"] == 0]["Age"], label="Not Survived", fill=True)
sns.kdeplot(df[df["Survived"] == 1]["Age"], label="Survived", fill=True)
plt.legend()
plt.show()
```

### Multivariate Analysis

- #### Bar Plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.barplot(x="Pclass", y="Fare", hue="Sex", data=df, palette="Set2")
plt.show()
```
The `hue` parameter will tell us the males and females travelling in all the classes along with fare.

- #### Box Plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x=titanic["Sex"], y=titanic["Age"], hue=titanic["Survived"])
plt.show()
```
Here, the `hue` is used to do multivariate analysis, unlike in bivariate analysis example of the box plot, where `hue` was only used for coloring.

If the variables are more than three we can use `catplot`.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.catplot(
    x="Sex", y="Age", hue="Survived", 
    col="Pclass",   # 4th variable
    row="Embarked", # 5th variable
    kind="box", data=df
)
plt.show()
```
- #### Distribution Plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.kdeplot(df[df["Pclass"] == 1]["Age"], label="Class 1", fill=True)
sns.kdeplot(df[df["Pclass"] == 2]["Age"], label="Class 2", fill=True)
sns.kdeplot(df[df["Pclass"] == 3]["Age"], label="Class 3", fill=True)
plt.legend()
plt.show()
```
or

Use `hue` instead of filtering manually.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.kdeplot(data=df, x="Age", hue="Pclass", fill=True, palette="Set2")
plt.show()
```
or

If you want more than ~3 categories, overlays get messy.
Better to **facet** (split plots) with `col` or `row`:

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.displot(data=df, x="Age", hue="Survived", col="Pclass", row="Sex", kind="kde", fill=True)
```

## 3. Categorical - Categorical

### Bivariate Analysis

- #### Cross Tab

Show frequencies in matrix form.

```python
import pandas as pd

pd.crosstab(titanic["Pclass"], titanic["Survived"])
```

- #### Heat Map

Heat maps are used when the `crosstab` matrix become very large and complex.

We use the `crosstab` to visualize the heat maps.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(pd.crosstab(titanic["Pclass"], titanic["Survived"]))
plt.show()
```
- #### Cluster Map

The cluster map is similar to heat map, but the difference is that is shows the closeness between same values. If two values are same the are placed next to each other.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.clustermap(pd.crosstab(titanic["SibSp"], titanic["Survived"]))
plt.show()
```

### Multivariate Analysis

- #### Cross Tab

```python
import pandas as pd

pd.crosstab(index=titanic["Pclass"], columns=[titanic["Survived"], titanic["Sex"]])
```

## Miscellaneous 

- ### Pair Plot

Collection of scatter plots.

If we have multiple **numerical** columns and we want to plot scatter plot with all other scatter plots.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.pairplot(iris, hue="species")
plt.show()
```
- ### Line Plot

It is drawn between **numerical** vs **numerical** data. It is a special case of scatter plot i.e. joining all points of scatter plot.

We should use line plot when the data on `x-axis` is time based.

```python
import matplotlib.pyplot as plt
import seaborn as sns

data = flights.groupby("year").sum().reset_index()
sns.lineplot(data["year"], data["passengers"])
plt.show()
```
- ### Pivot Table

A pivot table is just a way to summarize data:
- You pick what goes on the rows (`index`),
- what goes on the columns (`columns`),
- what values you want to calculate (`values`),
- and how to calculate them (`aggfunc`).

#### Basic Example

Count how many passengers in each class.

```python
df.pivot_table(index="Pclass", values="Survived", aggfunc="count")
```
#### Add Columns

Now split by `Sex`:

```python
df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="count")
```

#### Use Mean Instead of Count

```python
df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean")
```

#### Multiple Aggregations

```python
df.pivot_table(
    index="Pclass", 
    columns="Sex", 
    values="Survived", 
    aggfunc=["mean", "count", "sum"]
)
```
## Autonomous EDA Tools

Here are some tools that do much of the EDA for you.

### 1. Ydata-Profiling (a.k.a Pandas Profiling)

- Install the library using pip.
```bash
$ pip install ydata-profiling
```
- Usage

```python
import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport

# Example DataFrame
df = pd.read_csv("your_dataset.csv")

# Generate profile
profile = ProfileReport(df, title="Pandas Profiling Report", explorative=True)

# Display in Jupyter Notebook
profile.to_notebook_iframe()

# Or save as HTML
profile.to_file("report.html")
```

`explorative=True` means the report will be more detailed and interactive compared to the standard version.

### Plot bar plots between all numerical and categorical column

```python
def plot_all_barplots_grid(data, cat_cols=None, num_cols=None, cols=3, figsize=(6,4)):
    """
    Plots barplots between all categorical and numerical columns in a grid.
    
    Parameters:
        data (pd.DataFrame): Input DataFrame
        cat_cols (list): Optional list of categorical columns
        num_cols (list): Optional list of numerical columns
        cols (int): Number of plots per row in grid
        figsize (tuple): Size of each subplot (width, height)
    """
    
    # Detect categorical & numerical columns if not provided
    if cat_cols is None:
        cat_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
    if num_cols is None:
        num_cols = data.select_dtypes(include=['number']).columns.tolist()

    print(f"Categorical Columns: {cat_cols}")
    print(f"Numerical Columns: {num_cols}")

    # Make all pairs of categorical and numerical columns
    pairs = [(cat, num) for cat in cat_cols for num in num_cols]
    n_plots = len(pairs)

    # Setup grid
    rows = math.ceil(n_plots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * figsize[0], rows * figsize[1]))
    axes = axes.flatten()

    # Create plots
    for i, (cat, num) in enumerate(pairs):
        sns.barplot(x=cat, y=num, data=data, estimator='mean', ci=None, ax=axes[i])
        axes[i].set_title(f"{num} by {cat}")
        axes[i].tick_params(axis='x', rotation=45)

    # Remove extra empty subplots if any
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()
```