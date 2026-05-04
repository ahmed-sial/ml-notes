# EDA using Univariate Analysis

The analysis which is done using single variable or independent analysis of every columns in the dataset, is called univariate analysis.

When doing univariate analysis, our main focus is to visualize the data using graph etc.
- First we will determine the type of data in the column i.e. numerical or categorical.
- Draw graphs based on the category of data.

We will use the famous *titanic* dataset for univariate analysis.

## 1. Categorical Data

- ### Count Plot

Gives the frequency of all the categories in that specific column.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x=df["Survived"])
sns.countplot(x="Survived", data=df)
plt.show()
```
or

```python
import matplotlib.pyplot as plt

df["Survived"].value_counts() # gives the count
df["Survived"].value_counts().plot(kind="bar")
plt.show()
```

- ### Pie Chart

Gives the frequency of all the categories in that specific column but in percentage.

```python
import matplotlib.pyplot as plt

df["Survived"].value_counts().plot(kind="pie", autopct="%.2f%%")
plt.show()
```
## 2. Numerical Data

- ### Histogram

Check the distribution of data. This is used to analyse numerical data as categorical data by making them fall into distributions or categories like `0-10`, `11-20` etc.

```python
import matplotlib.pyplot as plt

plt.hist(df["Age"], bins=50)
plt.show()
```
The ranges of the categories in histogram can be adjusted using `bins` parameter.

- ### Distribution Plot

Imporved version of Histogram. Helps identify central tendencies (mean, median, mode), outliers, and overall shape of data, such as skewness and normality.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.displot(df["Age"], kde=True)
plt.show()
```
or

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.kdeplot(df["Age"], fill=True) # fill=True shades under the curve
plt.show()
```
The KDE plot give the Probability Density Function (PDF). We can also get PDF from this.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df["Age"], kde=True, stat="density")  # PDF + KDE curve
plt.show()
```
- ### Box Plot

Box plots are used to visualize the distribution, center, and spread of numeric data, compare data across multiple groups, and identify outliers and skewness. They provide a high-level summary of a dataset's key statistics (median, quartiles, range, and outliers) at a glance.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x="Age", data=df)
plt.show()
```

- ### Frequency Polygon

Frequency polygons are used to visualize grouped frequency distributions, understand the shape of a distribution, and compare multiple datasets by overlaying their lines on a single graph. They are particularly useful for showing trends in continuous data, and for displaying cumulative frequency distributions.  

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df["Age"], bins=20, element="poly", fill=False)
plt.show()
```

- ### Plot graph for all

```python
# Function to plot histograms for all numeric columns along with skewness and kurtosis
def show_histplot(data, exclude, rows, cols):
    numeric_cols = data.select_dtypes(include='number').columns.drop(exclude)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 10))
    axes = axes.flatten()  # flatten 2D grid to 1D for easy indexing
    
    for i, col in enumerate(numeric_cols):
        sns.histplot(data[col], bins=50, ax=axes[i], kde=True)
        axes[i].set_title(col)
        
        # Calculate skewness & kurtosis
        skew_val = data[col].skew()
        kurt_val = data[col].kurt()
        
        # Position text near top-right of subplot
        xmax = data[col].max()
        ymax = axes[i].get_ylim()[1]
        axes[i].text(xmax, ymax*0.9, f"Skewness: {skew_val:.2f}", 
                     ha="right", fontsize=9, color="red")
        axes[i].text(xmax, ymax*0.8, f"Kurtosis: {kurt_val:.2f}", 
                     ha="right", fontsize=9, color="blue")
    
    # Hide any empty subplots (if grid > number of columns)
    for j in range(i+1, rows*cols):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.show()
# Usage
show_histplot(data=df, exclude=["Outcome"], rows=4, cols=2)
```