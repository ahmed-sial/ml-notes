# Logistic Regression

Logistic regression is a supervised machine learning algorithm primarily used for binary classification, predicting a discrete, categorical outcome like "yes/no" or 0/1. 

The prerequisite of logistic regression in that our data should be linearly seperable or should be almost linearly seperable, which means that our data can be seperated with the help of line (2-D), plane (3-D) or hyperplane (4-D onwards).

There are two approaches to solve logistic regression:

- Perceptron Trick
- Sigmoid Function

## Perceptron Trick

The perceptron trick is the core learning algorithm for a single-layer perceptron, a fundamental type of neural network. This algorithm iteratively adjusts the perceptron's weights and bias to correctly classify training data, a process that moves the decision boundary closer to misclassified points. The trick is only guaranteed to converge if the data is linearly separable.

The good point for this technique is that it gives the solution easily, but the problem is that we will not get the best possible solution by using it.

So in perceptron trick the end goal is to find the best-fit line (2-D) that seperates the two classes. Unlike linear regression, the equation of line in logistic regression is as:

$$Ax+By+C=0$$

or, suppose the input columns or features in data are denoted by $x_1$, $x_2$ ... $x_n$, then

$$Ax_1+Bx_2+Cx_3... + I=0$$

where $I$ is y-intercept.

So our end goal is to find the coefficient $A$, $B$, $C$ ... with the features in the above equation, so that we can classify the classes provided in the data.

### Procedure

Here we will consider $2D$ data for simplicity and take placement example, the green dots show that these people have got placement and blue shows no placement:

!["Perceptron 00"](./perceptron_00.png)

Then the equation will become:

$$Ax+By+C=0$$

1. First we start with random values of $A$, $B$, and $C$, or we start with random line with random coefficients values (both are same things). Like this:

!["Perceptron 01"](./perceptron_01.png)

Here we assume that everyone on the right side of line are those who are in positive region (got placement) and the points on left are in negative region (no placement).

Here our initial line is predicting that all points will secure placement, which is wrong and line is performing terribly. So we want to move the incorrect line (red) and move it to best position (orange).

!["Perceptron 02"](./perceptron_02.png)

2. Now we will run a loop. Generally the loop is run 1000 times. Everytime in loop a random point is selected. Then a question is asked from that selected point, that "is the line in right position or wrong position according to that point's perspective". 

Suppose we selected a point that was green, and the right region of line is green (positive) and left region is negative (blue). If we ask it the question about line's position, the point will say that it is in right position because point is green in color and the right region where point is located, is also green. So line will stay same.

!["Perceptron 03"](./perceptron_03.png)

Now suppose a blue point is selected. Again the question is asked and point says that the line is in wrong position. It says that I should be in blue region, but according to line position I am in green position. So it says to move the line across me. So we will make changes in the coefficients that that selected blue point will be in right position.

!["Perceptron 04"](./perceptron_04.png)

The loop is run until:

- Convergence -> until the number of mis-classified points is zero. All points are classified correctly.

- 1000 times.

### How to label regions?

How to know that the particular region is green and other is blue, or one is positive and other is negative?

Now let's see how to identify the positive region and negative region of line.

Suppose line is

$$Ax+By+C=0$$

then the positive region would be as:

$$Ax+By+C>0$$

and the negative region would be as:

$$Ax+By+C<0$$

### Transformation

Let's see that how the line is transformed. Obviously the transformation is occurred by changing the values of $A$, $B$ and $C$.

- If we change $C$, then transformation is up and down parellely to the original line:

!["Perceptron 05"](./perceptron_05.png)

- If we change $A$, then the transformation is with respect to the y-axis (treating y-axis as pivot), like:

!["Perceptron 06"](./perceptron_06.png)

- If we change $B$, then the transformation is with respect to the x-axis (treating x-axis as pivot), like:

!["Perceptron 07"](./perceptron_07.png)

Now let's understand the transformation with an example.

Suppose we have data like this:

!["Perceptron 08"](./perceptron_08.png)

Here the two points are classified correctly and two are not correctly classified.

!["Perceptron 09"](./perceptron_09.png)

Now the correctly classified points will make no change to the line. The changes to the line will be made by the mis-classified points.

Let's see the blue mis-classified point first. According to that point the line will move to the right direction, so that the blue point can lie on blue region.

Assume the equation of line is:

$$2x+3y+5=0$$

and the coordinates of the mis-classified blue point is $(4,5)$.

Now if we want to move the line towards the blue point, the perceptron trick states the following:

- Add `1` in the coordinate points like this

$$(4, 5, 1)$$

- The write the all the coordinates of the line and subtract from the coordinates of point.

$$\quad\qquad2\qquad3\qquad5$$
$$-\qquad4\qquad5\qquad1$$
$$------------$$
$$\qquad-2\qquad-2\qquad4$$

So the new equation of line would be:

$$-2x-2y+4=0$$

Now the new line will automatically move the mis-classified blue point to its negative region, i.e. towards blue region.

Here we can confirm it, by using equation:

$$-2x-2y+4<0$$

If this equation satisfies the points then the point is in negative region.

---
Let's see the green mis-classified point. According to that point the line will move to the left direction, so that the green point can lie on region.

Assume the equation of line is:

$$2x+3y+5=0$$

and the coordinates of the mis-classified blue point is $(1,3)$.

Now if we want to move the line towards the green point, the perceptron trick states the following:

- Add `1` in the coordinate points like this

$$(1, 3, 1)$$

- The write the all the coordinates of the line and subtract from the coordinates of point.

$$\quad\qquad2\qquad3\qquad5$$
$$+\qquad1\qquad3\qquad1$$
$$------------$$
$$\qquad3\qquad6\qquad6$$

So the new equation of line would be:

$$3x+6y+6=0$$

Now the new line will automatically move the mis-classified green point to its positive region, i.e. towards blue region.

Here we can confirm it, by using equation:

$$-2x-2y+4>0$$

If this equation satisfies the points then the point is in positive region.

**NOTE: When we want to move the line towards negative region, then we will add, and when we want to move the line towards positive region, then we will subtract.**

In ML, we don't apply such huge transformation, instead we do it in little steps. We use a constant called learning rate which is hyperparameter and is configured by our own choice.

So when we do subtraction or additon of points and line, first we mulitply the coordinates of point with learning rate and the do arithmetic. So, it would be like:

$$\quad\qquad2\qquad3\qquad5$$
$$+\qquad0.01\qquad0.03\qquad0.01$$
$$------------$$
$$\qquad2.01\qquad3.03\qquad5.01$$

The formula for new coefficients of line $A$, $B$ ..., would be

$$coef_{new}=coef_{old} - \eta * coord$$

Due to this our change will be gradual and smooth.

### Algorithm

Now, let's discuss the algorithm for perceptron trick.

Suppose we have data like:

|cgpa|iq|placement|
|:---:|:---:|:---:|
|7.5|61|1|
|3.5|109|1|
|8.8|89|0|

Also, let's change the notations of our equation like:

$$w_o+w_1x_1+w_2x_2=0$$

where,

$$w_o=C, w_1=A, w_2=B$$

Now we will change the data by adding a ones column at start.

|x0|cgpa|iq|placement|
|:---:|:---:|:---:|:---:|
|1|7.5|61|1|
|1|3.5|109|1|
|1|8.8|89|0|

The equation now becomes:


$$w_ox_o+w_1x_1+w_2x_2=0$$

this equation is same as the previous one, replacing $x_o$ to `1` has same effect. We did this to make a general equation from it.

$$
\sum_{i=0}^{2} w_ix_i=0
$$

For $n$ dimensions:

$$
\sum_{i=0}^{n} w_ix_i=0
$$

Now a question arises, that how will our model make prediction?

Suppose that our model has been trained and our model knows the values of $w_o$, $w_1$, $w_2$. Let's take the first point in data and make prediction. 

|x0|cgpa|iq|placement|
|:---:|:---:|:---:|:---:|
|1|7.5|61|1|

The equation becomes:

$$
w_o+7.5w_1+61w_2
$$

We know the values of $w_o$, $w_1$, $w_2$. So this will result in a number.

- If the number is greater than or equal to zero then the model will predict that placement is secured.
- If the number is less than zero then the model will predict no placement.

This can also be written as dot product of matrices:

$$
\begin{bmatrix}
w_o & w_1 & w_2
\end{bmatrix}
.
\begin{bmatrix}
x_o \\
x_1 \\
x_2 \\
\end{bmatrix}
= 0
$$

Which will also result in:

$$w_ox_o+w_1x_1+w_2x_2=0$$

So the algorithm will be:

- Decide epoch value (e.g. 1000), and $\eta$ (e.g $\eta=0.01$)
- Then we will randomly select a point.
- Then we will apply following conditions:

    - If the selected **row $x_i \in N$ (actually point belogs to negative region) and $\sum_{i=0}^2 w_ix_i \geq 0$ (but according to model it belongs to positive region)**, so this is a negative point stuck in positive region, for this we will right this:
    $$
    w_{new}=w_{old} - \eta * x_i
    $$

    - If the selected **row $x_i \in P$ (actually point belogs to positive region) and $\sum_{i=0}^2 w_ix_i < 0$ (but according to model it belongs to negative region)**, so this is a positive point stuck in negative region, for this we will right this:
    $$
    w_{new}=w_{old} + \eta * x_i
    $$

### Simplified Algorithm

This is the algorithm we made so far:


!["Perceptron 10"](./perceptron_10.png)

Now the simplified version would be:

- Decide epoch value (e.g. 1000), and $\eta$ (e.g $\eta=0.01$)
- Then we will randomly select a point.
- Then without any condition apply this formula:

$$w_{new}=w_{old}+\eta*(y_i - \hat{y_i})*x_i$$

Let's discuss how this works:

|Sr. no|$y_i$|$\hat{y_i}$|$y_i - \hat{y_i}$|is_correct_prediction|
|:---:|:---:|:---:|:---:|:---:|
|1|1|1|0|Yes|
|2|0|0|0|Yes|
|3|1|0|1|No|
|4|0|1|-1|No|

- For the case 1, the acutal result is `True`, and predicted result is also `True`, so $(y_i - \hat{y_i})$ will become `0`. Then equation will become

$$w_{new}=w_{old}$$

Which means no change in the coefficients.

Also we can see the changes in formula by looking into other cases.


### Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

# Make a dummy classification dataset
X, y = make_classification(n_samples=100, n_features=2, n_informative=1,n_redundant=0,
                           n_classes=2, n_clusters_per_class=1, random_state=41,hypercube=False,class_sep=10)

# Plot the data
plt.figure(figsize=(10,6))
plt.scatter(X[:,0],X[:,1],c=y,cmap='winter',s=100)
plt.show()
```

!["Code 00"](./code_00.png)

```python
# Return 1 or 0 based on value passed
def step(z):
    return 1 if z>0 else 0

# Perceptron algorithm
def perceptron(X,y):
    # Add ones column at start
    X = np.insert(X,0,1,axis=1)

    # Initialize all weights to one
    weights = np.ones(X.shape[1])

    # Set learning rate
    lr = 0.1
    
    for i in range(1000):

        # Select random point
        j = np.random.randint(0,100)

        # Calcualte y_hat by dot product of selected point and weights
        y_hat = step(np.dot(X[j],weights))

        # Apply formula
        weights = weights + lr*(y[j]-y_hat)*X[j]
        
    return weights[0],weights[1:]

intercept_,coef_ = perceptron(X,y)
```

To plot the classification line:

```python
m = -(coef_[0]/coef_[1])
b = -(intercept_/coef_[1])

x_input = np.linspace(-3,3,100)
y_input = m*x_input + b

plt.figure(figsize=(10,6))
plt.plot(x_input,y_input,color='red',linewidth=3)
plt.scatter(X[:,0],X[:,1],c=y,cmap='winter',s=100)
plt.ylim(-3,2)
plt.show()
```

!["Code 01"](./code_01.png)

## Enhancing Logistic Regression

Until now, we have looked into the perceptron trick and did classification, but it doesn't classify properly. It stops if all the points are correctly classified or epoch are completed, this could work for training data, but can make error on test and new data. So now we will look into better approach for logistic regression.

In our perceptron trick, only the mis-classified points had say in changing the position and orientation of line. But now we will change that.

### Main Strategy

- Along with misqualified points, the correctly qualified points will also be capable of changing the position and orientation of line.
- As we knew that mis-classified points pull the line towards them, but now the correclty classified points will push the line away from them.
- So the benefit is that if all the points are correctly classified, even then the line will have to move until equilibrium is reached between both the classes.
- The push and pull of the line by the point will also depend on the distance of point from the line.

    1. **Mis-classified points:**
        - Close to line: pulls line with less magnitude (slowly).
        - Far from line: pulls line with more magnitude (quickly).

    2. **Correctly classified points:**
        - Close to line: pushes line with more magnitude (quickly).
        - Far from line: pushes line with less magnitude (slowly).

To achieve all this, we will change the mechanics of the original derive equation:

$$
w_{new} = w_{old} + (y_i - \hat y_i) * x_i
$$

As discussed earlier in the perpeptron trick that the part of equation:

$$
(y_i - \hat y_i)
$$

will become either `0` or `1`. But now we don't want it to be zero. Now we have to make changes for mis-classfied and correctly classified point.

|Sr. no|$y_i$|$\hat{y_i}$|$y_i - \hat{y_i}$|is_correct_prediction|
|:---:|:---:|:---:|:---:|:---:|
|1|1|1|0|Yes|
|2|0|0|0|Yes|
|3|1|0|1|No|
|4|0|1|-1|No|

For first two cases it becomes zero, which we want to prevent. So that the correctly classified points can also change the orientation of line.

So we want to:

$$
(y_i - \hat y_i) \neq 0
$$

But here the $y_i$ is actual data's outcome, which we can't change, but we can change $\hat y_i$ because it is model prediction.

Where model predicted the outcome based on the following formula:

$$
\sum_{i=0}^n w_ix_i
$$

So for `2-D` data it would be like:

$$
w_1x_1 + w_2x_2 + w_o = 0
$$

So here we replace the $x_1$, $x_2$ with provided values and based on the sign of the resultant value we predicted the outcome, either `0` or `1`.

Now our target is to prevent the value of $\hat y_i$ to not be equal to `0` or `1`, but some other number so that our term $(y_i - \hat y_i) \neq 0$, now we don't have to use the `step` function.

So now we have to replace the `step` function with another function called `sigmoid` function.

### Sigmoid Function

Sigmoid function is a mathematical function whose equation is:

$$
\sigma(z) = \frac {1}{1 + e^{-z}}
$$

where the graph is like:

!["Sigmoid Function Graph"](./sigmoid_func.png)

where on `x-axis` is $z$nd on `y-axis` is $\sigma (z)$.

- If the value of `z` is high, then y is tending to reach `1`, but will not be completely `1` (it becomes `1` when $z = +\infin$).
- If the value of `z` is low, then y is tending to reach `0`, but will not be completely `0` (it becomes `0` when $z = -\infin$).

So,

$$
-\infin < z < +\infin
$$

and

$$
0 < z < 1
$$

Now after calculating the following expression:

We will give the result to sigmoid function, rather than step function. So,

$$
z = \sum_{i=0}^{n} w_ix_i
$$

Give result to sigmoid function:

$$
\sigma(z) = \frac {1}{1 + e^{-z}}
$$

- If the value of $\sigma(z)$ is positive then we are sure that $\sigma(z) \geq 0.5$ and outcome is `1`.
- If the value of $\sigma(z)$ is negative then we are sure that $\sigma(z) < 0.5$ and outcome is `0`.

Apart from that we have another benefit of sigmoid function. Let's understand this with an example:

**{PICTURE}**

- If the point is on the line, then result of sigmoid function would be `0.5`, because $\sum w_ix_i = 0$.

- If we look on green points, the value of $\sum w_ix_i$ will be $> 0$ and value of $\sigma > 0.5$, so farther the points the value of $\sum w_ix_i$ will be greater than previous points and value of $\sigma$ will also be greater and tends to reach `1`.

- If we look on blue points, the value of $\sum w_ix_i$ will be $< 0$ and value of $\sigma < 0.5$, so farther the points the value of $\sum w_ix_i$ will be lesser than previous points and value of $\sigma$ will also be  lesser and tends to reach `0`.

We can see the sigmoid function as in terms of probability.

$$
\sigma(z) = P(z)
$$

So above three points about sigmoid function is also applicable in terms of probability function.

If we take our placement example, the more the point is far from the line in positive region, it has more probability of securing the placement, and the more the point is far from the line in negative region, it has less probability of securing placement.

So the gradient of the graph from $0-1$ is gradient of securing placement.

If we denote securing placement as $Y$ and no placement as $N$, then we can find the probability of no placement by formula:

$$
P(N) = 1 - P(Y)
$$

So, if there is a point in positive region whose probability of securing placement is $P(Y) = 0.7$, then its probility of not securing placement will be $P(N) = 0.3$. So the sigmoid function is able to give our problem a probablistic view, and by using these probabilities we will make changes in our original formula of perceptron trick.

So,

$$
w_{new} = w_{old} + \eta (y_i - \hat y_i)* x_i
$$

$$
where, y_i = \sigma(z) = \frac {1}{1 + e^{-z}}
$$
$$
where, z = \sum_{i=0}^{n} w_ix_i
$$

When we replace step function with sigmoid function, there is minor improvement, but still it is not the best solution. The combination of perceptron trick and sigmoid function doesn't gaurantee to provide best solution.

So, we will find the best solution with the ML way, by finding the loss function (just like we found the loss function in linear regression).

## Loss Function

Based on the following two models which one of them is better.

!["Model1 Vs Model2"](./loss_function_00.png)

By looking at the picture obviously the model `M2` is better than `M1`, because `M2` is correctly classifying the points.

But how about this, now which model is better, red one or yellow one.

!["Loss Function 01"](./loss_function_01.png)

From this point of view it is hard to decide which one of them is better.

So the solution to this problem is loss function. Loss function will tell us that which of the model is better.

Now to derive the loss function we will use a concept named, **maximum likelihood** (which is related to probabilities).

Now we will find it mathematically that which model is better than other, and to achieve this the sigmoid function will help us.

**{HANDWRITTEN PICTURE}**

But there is a problem with this approach. We are multiplying all the numbers, so what if we have thousands of points, then our product will eventually be so small that it'll make no difference at all because it will be approximately equal to zero. So by some way we have to convert this product to sum.

We don't just directly replace product with summation, we replace it by taking $\log$. So according to above example it would become:

$$
\log(max) = \log(0.7) + \log(0.4) + \log(0.4) + \log(0.8)
$$

There is a little problem here. As our predictions (probablities) vary from `[0-1]`, and for this range the $\log$ will always be negative. So we will convert all the $\log$ negative signed.

$$
E = -\log(0.7) -\log(0.4) -\log(0.4) -\log(0.8)
$$

This is called **Cross Entropy**.

When we do summation of negative $\log$ of maximum likelihood, then it is called **Cross Entropy**.

So now we are calculating cross entropy rather than maximum likelihood.

Another important point is that we were maximizing maximum likelihood (by finding the maximum product), but in cross entropy we try to minimize cross entropy. So model with minimum cross entropy will be best model.

Let's find the generalized formula for it:

$$
E = -\log(\hat y_1) -\log(\hat y_2) -\log(\hat y_3) -\log(\hat y_4)
$$

To make it more general and error prone:

$$
\boxed{E = \sum_{i=1}^{n} -y_i\log(\hat y_i) -(1-y_i)\log(\hat y_i)}
$$

This is called **Log-Loss Error** or **Binary Cross Entropy**.

So we have to find such values of $w_o$, $w_1$, $w_2$..., $w_n$, so that log-loss error is minimized. But we don't have a closed form solution for this. So we will minimize this with gradient descent.

## Logistic Regression and Gradient Descent

Suppose we have dataset with `m` rows and `n` columns. Let's represent them with the help of matrix for convenience.

$$
\begin{bmatrix}
x_{11} & x_{12} & \dots  & x_{1n} & \vert & y_{1} \\
x_{21} & x_{22} & \dots  & x_{2n} & \vert & y_{2} \\
\vdots & \vdots & \ddots & \vdots & \vdots & \vdots \\
x_{m1} & x_{m2} & \dots  & x_{mn} & \vert & y_{m}
\end{bmatrix}
$$

Now to calculate $\hat y_i$ for each sample we can do like:

- For sample number 1:
$$
\hat y_1 = \sigma (w_1x_{11} + w_2x_{12} + w_3x_{13} + \dots + w_nx_{1n} + w_o)
$$

and similarly for n sample, so in matrix form:

$$
\begin{bmatrix}
\hat{y}_1 \\
\hat{y}_2 \\
\vdots \\
\hat{y}_m
\end{bmatrix}
=
\begin{bmatrix}
\sigma \!\left( w_0 + w_1 x_{11} + w_2 x_{12} + \cdots + w_n x_{1n} \right) \\
\sigma \!\left( w_0 + w_1 x_{21} + w_2 x_{22} + \cdots + w_n x_{2n} \right) \\
\vdots \\
\sigma \!\left( w_0 + w_1 x_{m1} + w_2 x_{m2} + \cdots + w_n x_{mn} \right)
\end{bmatrix}
$$

$$
\hat{Y} = 
\sigma \!\left(
\begin{bmatrix}
w_0 + w_1 x_{11} + w_2 x_{12} + \cdots + w_n x_{1n} \\
w_0 + w_1 x_{21} + w_2 x_{22} + \cdots + w_n x_{2n} \\
\vdots \\
w_0 + w_1 x_{m1} + w_2 x_{m2} + \cdots + w_n x_{mn}
\end{bmatrix}
\right)
$$

$$
\hat{Y} = 
\sigma \!\left(
\begin{bmatrix}
1 & x_{11} & x_{12} & \dots  & x_{1n}  \\
1 & x_{21} & x_{22} & \dots  & x_{2n}  \\
\vdots & \vdots & \ddots & \vdots \\
1 & x_{m1} & x_{m2} & \dots  & x_{mn} 
\end{bmatrix}

\begin{bmatrix}
w_o \\
w_1 \\
\vdots \\
w_m
\end{bmatrix}
\right)
$$

$$
X =
\begin{bmatrix}
1 & x_{11} & x_{12} & \dots  & x_{1n}  \\
1 & x_{21} & x_{22} & \dots  & x_{2n}  \\
\vdots & \vdots & \ddots & \vdots \\
1 & x_{m1} & x_{m2} & \dots  & x_{mn} 
\end{bmatrix}
,
W = 
\begin{bmatrix}
w_o \\
w_1 \\
\vdots \\
w_m
\end{bmatrix}
$$

$$
\hat{Y} =
\sigma(XW)
$$

Now we will write the loss function derived earlier in matrix form.


$$E = -\frac{1}{m} \sum_{i=1}^{m} y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i)$$

$$E = -\frac{1}{m} \left[ \sum_{i=1}^{m} y_i \log(\hat{y}_i) + \sum_{i=1}^{m} (1-y_i) \log(1-\hat{y}_i) \right]$$


$$\sum_{i=1}^{m} y_i \log(\hat{y}_i) = y_1 \log(\hat{y}_1) + y_2 \log(\hat{y}_2) + \dots + y_m \log(\hat{y}_m)$$

$$
\sum_{i=1}^{m} y_i \log(\hat{y}_i) =
\begin{pmatrix}
y_1 &
y_2 &
y_3 &
\dots &
y_n
\end{pmatrix}
\begin{pmatrix}
\log(\hat y_1) \\
\log(\hat y_2) \\
\vdots \\
\log(\hat y_n) \\
\end{pmatrix}
$$

$$
\sum_{i=1}^{m} y_i \log(\hat{y}_i) =
\begin{pmatrix}
y_1 &
y_2 &
y_3 &
\dots &
y_n
\end{pmatrix}
.
\log
\begin{pmatrix}
\hat y_1 \\
\hat y_2 \\
\vdots \\
\hat y_n \\
\end{pmatrix}
$$

$$
\sum_{i=1}^{m} y_i \log(\hat{y}_i) =
Y\log \hat Y = 
Y\log (\sigma (XW)) 
\qquad \because \hat Y = \sigma(XW)
$$

Also,
$$
\sum_{i=1}^{m} (1-y_i) \log(1- \hat y_i) =
(1 - Y)\log(\sigma(1 - XW))
$$

So, the error function in terms of matrices will be:

$$
E = -\frac{1}{m}\left[Y\log \hat Y + (1-Y)\log(1- \hat Y) \right]
$$

$$
\boxed{E = -\frac{1}{m}\left[Y\log (\sigma(XW)) + (1-Y)\log(1- \sigma(XW)) \right]}
$$

Now we want such values of $W$ matrix so that $E$ is minimum. So let's apply gradient descent.

- First we will initialize $W$ matrix with some random values.
- Then we will select `epochs` and run a loop. Inside loop we will update $W$ matrix with this relation:

$$
W_{new} = W_{old} - \eta \: \nabla_w L
$$

Where,

$$
\nabla L(w_o, w_1, \dots, w_n)
= \left( 
\frac{\partial L}{\partial w_o},\,
\frac{\partial L}{\partial w_1},\,
\frac{\partial L}{\partial w_2},\,
\dots,\,
\frac{\partial L}{\partial w_n}
\right)
$$

Writing equation in terms of $\hat Y$ rather than $\sigma(XW)$:

$$
E = -\frac{1}{m}\left[Y\log \hat Y + (1-Y)\log(1- \hat Y) \right]
$$

Let's calculate derivative of term $(Y\log \hat Y)$:


$$
\begin{align*}
\frac{d}{dw}(Y \log \hat Y) 
&= Y \frac{d}{dw} \log \hat Y \\[6pt]
&= \frac{Y}{\hat Y} \frac{d}{dw} (\hat Y) \\[6pt]
&= \frac{Y}{\hat Y} \frac{d}{dw} \sigma(XW) \\[6pt]
&= \frac{Y}{\hat Y} \, \sigma(XW)\bigl[1 - \sigma(XW)\bigr] \frac{d}{dw}(WX) \\[6pt]
&= \frac{Y}{\hat Y} \, \hat Y(1 - \hat Y) X \\[6pt]
\frac{d}{dw}(Y \log \hat Y)&= Y (1 - \hat Y) X
\end{align*}
$$

Also,

$$
\begin{align*}
\frac{d}{dw} \bigl((1-Y)\log(1-\hat{Y})\bigr) 
&= (1-Y)\,\frac{d}{dw} \log(1-\hat{Y}) \\[6pt]
&= (1-Y)\,\frac{1}{1-\hat{Y}} \frac{d}{dw}[1-\hat{Y}] \\[6pt]
&= (1-Y)\,\frac{1}{1-\hat{Y}} \left(-\frac{d\hat{Y}}{dw}\right) \\[6pt]
&= -\frac{(1-Y)}{1-\hat{Y}} \frac{d\hat{Y}}{dw} \\[6pt]
&= -\frac{(1-Y)}{1-\hat{Y}} \Bigl[ \sigma(WX)\bigl(1-\sigma(WX)\bigr)\frac{d}{dw}(WX) \Bigr] \\[6pt]
&= -\frac{(1-Y)}{1-\hat{Y}} \Bigl[ \hat{Y}(1-\hat{Y})\frac{d}{dw}(WX) \Bigr] \\[6pt]
&= -(1-Y)\hat{Y}\,\frac{d}{dw}(WX) \\[6pt]
\frac{d}{dw} \bigl((1-Y)\log(1-\hat{Y})\bigr) &= -(1-Y)\hat{Y}\,X
\end{align*}
$$

So, the $\nabla L$ will become:

$$ \nabla L = -\frac{1}{m} \left[ y(1-\hat{y})X - \hat{y}(1-y)X \right] $$

$$ = -\frac{1}{m} \left[ y(1-\hat{y}) - \hat{y}(1-y) \right] X $$

$$ = -\frac{1}{m} \left[ y - y\hat{y} - (\hat{y} - y\hat{y}) \right] X $$
$$ = -\frac{1}{m} \left[ y - y\hat{y} - \hat{y} + y\hat{y} \right] X $$
The terms $-y\hat{y}$ and $+y\hat{y}$ cancel each other out.

$$\boxed{\nabla L = -\frac{1}{m} [ y - \hat{y} ] X}$$

Now, the gradient descent formula will become:

$$
\boxed{W_{new} = W_{old} - \eta \: \frac{1}{m}(y - \hat{y}) X}
$$

Where,

$$
W = 
\begin{pmatrix}
w_0 \\
w_1 \\
w_2 \\
\vdots \\
w_m
\end{pmatrix}, \quad
X =
\begin{pmatrix}
1 & x_{11} & x_{12} & \dots  & x_{1n}  \\
1 & x_{21} & x_{22} & \dots  & x_{2n}  \\
\vdots & \vdots & \ddots & \vdots \\
1 & x_{m1} & x_{m2} & \dots  & x_{mn} 
\end{pmatrix}, \quad
Y = 
\begin{pmatrix}
y_1 \\
y_2 \\
\vdots \\
y_m
\end{pmatrix}, \quad
\hat Y = 
\begin{pmatrix}
\hat y_1 \\
\hat y_2 \\
\vdots \\
\hat y_m
\end{pmatrix}
$$