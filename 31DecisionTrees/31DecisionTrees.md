# Decision Trees

A decision tree is a non-parametric supervised learning algorithm. It has a hierarchical, tree structure, which consists of a root node, branches, internal nodes and leaf nodes.

Decision Trees are the foundation for many classical machine learning algorithms like Random Forests, Bagging, and Boosted Decision Trees. The idea was to represent data as a tree where each internal node denotes a test on an attribute (basically a condition), each branch represents an outcome of the test, and each leaf node (terminal node) holds a class label.

Suppose we have a data set of a company as:

|Gender|Occupation|Suggestion|
|------|----------|----------|
|  F   | Student  | PUBG     |
|  F   |Programmer| Github   |
|  M   |Programmer| Whatsapp |
|  F   |Programmer| Github   |
|  M   | Student  | PUBG     |
|  M   | Student  | PUBG     |

Now if we forget about ML and analyze this data we can write a program for this data:

We can easily split the data based on occupation, that whenever there is student, we suggest PUBG regardless of gender and so on.

So we can easily write an if-else statement for this:

```python
def suggest():
    if occupation == "student":
        print("PUBG")
    else
        if gender == "female":
            print("Github")
        else
            print("Whatsapp")
```

This is the core idea that how decision trees work. **Decision trees are nothing but nested if-else conditions and they are built just like this.**

To show the working in form of tree we can do this:

!["Decision Trees 01](./decision_trees_01.png)

We have looked this example for categorical data. What if our data is numerical?

We can also apply decision trees in the case of numerical data.

Suppose we have data:

|Petal Length|Sepal Length|Type|
|---|---|---|
|1.34|0.34|Setosa|
|3.45|1.45|Versicolor|
|1.69|0.98|Setosa|
|2.56|1.79|Virginica|
|3.00|1.13|Versicolor|
|1.3|0.88|Setosa|

The tree for this data can be:

!["Decision Trees 02"](./decision_trees_02.png)

## Geometric Intuition

Here we will take the last example of flower types and see the geometrical intuition:

!["Decision Trees 03"](./decision_trees_03.png)

Decision trees cut the coordinate system and make sections by drawing lines (in 2-D), or by planes (in 3-D), or by hyperplanes (in > 3-D).

## Pseudo Code

1. Begin with your training dataset, which should have some feature variables and classification or regression output.
2. Determine the "best feature" in the dataset to split the data on; we will discuss more on how we define "best feature" later. This is very crucial part.
3. Split the data into subsets that contains the correct values for this best feature. This splitting basically defines a node on the tree i.e. each noede is a splitting point based on a certain feature fron our data.
4. Recursively generate new tree nodes by using the subset of data created from step 3.

So, the main idea of decision trees is as follows:

1. Programitically, decision trees are nothing but a giant structure of nested if-else condition.
2. Mathematically, decision trees use hyperplanes which run parallel to any one of the axes to cut coordinate system into hypercuboids.

## Terminologies

**Root Nodes** — It is the node present at the beginning of a decision tree from this node the population starts dividing according to various features.

**Decision Nodes** — the nodes we get after splitting the root nodes are called Decision Node

**Leaf Nodes** — the nodes where further splitting is not possible are called leaf nodes or terminal nodes

**Branch/Sub-tree** — just like a small portion of a graph is called sub-graph similarly a sub-section of this decision tree is called sub-tree.

## Advantages:

- Compared to other algorithms decision trees requires less effort for data preparation during pre-processing.
- A decision tree does not require normalization of data.
- A decision tree does not require scaling of data as well.
- Missing values in the data also do NOT affect the process of building a decision tree to any considerable extent.
- A Decision tree model is very intuitive and easy to explain to technical teams as well as stakeholders.

## Disadvantage:

- A small change in the data can cause a large change in the structure of the decision tree causing instability.
- The decision tree contains lots of layers, which makes it complex.
- Decision tree often involves higher time to train the model.
- It may have an overfitting issue, which can be resolved using the Random Forest algorithm.
- Prone to errors for imbalanced datasets.

**NOTE:** The logic of decision trees can also be applied to regression problems, hence are also named as CART (Classification and Regression Trees)

To understand how exactly decision trees work, we will look into two important concepts:

- Entropy
- Information Gain

## Entropy

In the most layman terms, entropy is nothing but the measure of disorder. Or you can call it the measure of purity/impurity. For example, we have three state of liquid, ice, water and vapor. Ice has least amount of entropy because it has least disorder of molecules, whereas vapors has most entropy as it has most disorder of molecules.

Now, let's take an example in terms of data science:

!["Decision Trees 04"](./decision_trees_04.png)

Now bases on these examples, which one has more entropy, A or B?

We can relate disorder to uncertainity, and uncertainity is directly related to knowledge. So basically we asking the question that, In which dataset can I predict more confidently. So more knowledge, less entropy. As a result A has more entropy.

Now, to calculate entropy in terms of mathematics, the formula is:

$$
E(S) = \sum_{i = 1}^{c} - P_i \log_2 (P_i)
$$

Where $p_i$ is simply the frequentist probability of an element/class 'i' in our data.

To understand this with an example, suppose we have 2 classes in our dataset, `Yes` and `No`. We have total 10 data points and 5 of them are `Yes` and 5 are `No`. So we will first find our $P_{yes}$ which is probability of finding `Yes` in entire dataset, which is 0.5, and same of $P_{no}$.

Then entropy will be

$$
E(S) = -P_{yes} \log_2(P_{yes}) - P_{no} \log_2(P_{no})
$$

## Observations

- More the uncertainty more is entropy.
- For a 2 class problem the minimum entropy is 0 and the maximum is 1 (when both classes have same probability i.e. `0.5`).
- For more than 2 classes the minimum entropy is 0 but the maximum can be greater than 1.
- Both $\log_2$ or $\log_e$ can be used to calculate entropy.

Here is a graph between entropy and probability:

!["Decision Trees 05"](./decision_trees_05.png)

Up until now we have calculated entropy for categorical variables, but what if we have continuous variables.

Suppose we have two datasets:

|Area|Built-in|Price|
|---|---|---|
|1200|1999|3.5|
|1800|1989|5.5|
|1400|1909|7.5|

|Area|Built-in|Price|
|---|---|---|
|1200|1999|4.5|
|1800|1989|6.5|
|1400|1999|2.5|

Now, to calculate which of above datasets have higher entropy, we can plot a KDE plot between both price.

Suppose the KDE plot is like this:

!["Decision Trees 06"](./decision_trees_06.png)

Suppose the lighter shade KDE is of first dataset and darker for other. The right question here to ask is that which of them is giving me more knowledge.

It is obviously the darker one, which is from -3 to +3, whereas the ligher one is from -1 to +1. So more knowledge, less entropy.

## Information Gain

Information Gain is a metric used to train decision trees. Specifically, this metric measures the quality of a split. The information gain is based on the decrease in entropy after a data set is split on an attribute. Constructing a decision tree is all about find attribute that returns the highest information gain.

The formula for IG is:

$$
IG = E(Parent) - \{Weighted Average\} * E\{Children\}
$$

Where $E(Parent)$ is entropy of entire dataset before splitting. Then after split we calculate the weighted average of entropy of all children.

Let's demostrate this with example:

| Outlook   | Temperature | Humidity | Windy | PlayTennis |
|-----------|-------------|----------|-------|------------|
| Sunny     | Hot         | High     | False | No         |
| Sunny     | Hot         | High     | True  | No         |
| Overcast  | Hot         | High     | False | Yes        |
| Rainy     | Mild        | High     | False | Yes        |
| Rainy     | Cool        | Normal   | False | Yes        |
| Rainy     | Cool        | Normal   | True  | No         |
| Overcast  | Cool        | Normal   | True  | Yes        |
| Sunny     | Mild        | High     | False | No         |
| Sunny     | Cool        | Normal   | False | Yes        |
| Rainy     | Mild        | Normal   | False | Yes        |
| Sunny     | Mild        | Normal   | True  | Yes        |
| Overcast  | Mild        | High     | True  | Yes        |
| Overcast  | Hot         | Normal   | False | Yes        |
| Rainy     | Mild        | High     | True  | No         |

### Step 1: Entropy of Parent

$$
E(P) = -p_y \log_2(p_y) - p_n \log_2(p_n)
$$

$$
E(P) = 0.94
$$

Now let's say we divide our entire data on basis of outlook column. One dataset will only have outlook value of sunny, other will have overcast, and third will have rainy. So,

**Sunny**

| Outlook   | Temperature | Humidity | Windy | PlayTennis |
|-----------|-------------|----------|-------|------------|
| Sunny     | Hot         | High     | False | No         |
| Sunny     | Hot         | High     | True  | No         |
| Sunny     | Mild        | High     | False | No         |
| Sunny     | Cool        | Normal   | False | Yes        |
| Sunny     | Mild        | Normal   | True  | Yes        |

**Overcast**

| Outlook   | Temperature | Humidity | Windy | PlayTennis |
|-----------|-------------|----------|-------|------------|
| Overcast  | Hot         | High     | False | Yes        |
| Overcast  | Cool        | Normal   | True  | Yes        |
| Overcast  | Mild        | High     | True  | Yes        |
| Overcast  | Hot         | Normal   | False | Yes        |


**Rainy**

| Outlook   | Temperature | Humidity | Windy | PlayTennis |
|-----------|-------------|----------|-------|------------|
| Rainy     | Mild        | High     | False | Yes        |
| Rainy     | Cool        | Normal   | False | Yes        |
| Rainy     | Cool        | Normal   | True  | No         |
| Rainy     | Mild        | Normal   | False | Yes        |
| Rainy     | Mild        | High     | True  | No         |

### Step 2: Entropy for children

$$
E(S) = 0.97
$$

$$
E(O) = 0
$$

$$
E(R) = 0.97
$$

### Step 3: Calculate weighted entropy of children

- Multiply each of entropy with weighted average in dataset.

$$
\text{Weighted entropy} = \frac{5}{14} \times 0.97 + \frac{4}{14} \times 0 + \frac{5}{14} \times 0.97
$$

$$
\text{WE(C)} = 0.69
$$

Here, $P(Overcast)$ is a leaf node as its entropy is `0`.

So whenever we get entropy of `0`, we do no more splitting on dataset. That is considered to be a leaf node.

### Step 4: Calcualte Information Gain

$$
IG = 0.97 - 0.69 = 0.28
$$

So, the information gain (or decrease in entropy/impurity) when you split this data on the basis of outlook column is 0.28.

### Step 5: Calculate IG for all columns

Whichever column has the highest information gain (maximum decrease in entropy) the algorithm will select that column to split the data.

### Step 6: Find IG recursively

Decision trees then applies a recursive greedy search algorithm in top bottom fashion to find IG at every level of the tree.

Once a leaf node is reached (Entropy = 0), no more splitting is done.

## Gini Impurity

Just like entropy, gini impurity is a metric to measure the purity of stability of child dataset on splitting of parent dataset. The only difference is formula.

$$
G_I = 1 - ((P_y)^2 + (P_n)^2)
$$

Suppose we have binary classification, where $P_{yes} = 1$ and $P_{no} = 0$, in this case $E = 0$ and $G=0$, but when we have $P_{yes} = 0.5$ and $P_{no} = 0.5$, $E = 1$ and $G = 0.5$, so graphically:

!["Decision Trees 07"](./decision_trees_07.png)

There is also an important hyperparameter known as depth of tree. This hyperparamter is the cause of overfitting and underfitting of model.

### Overfitting

Let's first understand overfitting with an example:

!["Decision Trees 08"](./decision_trees_08.png)

Here suppose that the point `100` and `2` are noisy/outliers/erroneous data points, so it means that all our if-else condition and tree is eventually relying on those points that are outliers. This will work on training data but not on testing data.

Also, we have a hyperparamter named `max_depth` which has default values of `None`, which means that algorithm will work until it finds all the leaf nodes, and in these types of cases there is huge chance of overfitting.

### Underfitting

Suppose now we have set `max_depth=1`, then we will have tree like this:

!["Decision Trees 09"](./decision_trees_09.png)

If point reaches `140` then we will see `Yes` are more than `No`. So this point will belong to `Yes`. This is a case of underfitting.

So we will solve this underfitting and overfitting problem by setting `max_depth` paramter.

## Handling Numerical Data
