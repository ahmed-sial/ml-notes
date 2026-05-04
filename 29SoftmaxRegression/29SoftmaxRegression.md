# Softmax Regression

Softmax regression, also known as multinomial logistic regression, is a supervised learning algorithm for multi-class classification that generalizes logistic regression. It uses the softmax function to produce a probability distribution over multiple classes, with the class having the highest probability being the predicted class for a given input. Unlike binary logistic regression, which handles two classes, softmax regression is designed for mutually exclusive classes, outputting a probability for each class that sums to one.

As softmax regression depends on softmax function, which is:

$$
\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^k e^{z_j}}, \text{k = no. of classes}
$$

So, softmax is a function that gives us probability by providing value of $z$.

Also,

$$
0 < \sigma < 1
$$

And,

$$
\sigma(z)_1 + \sigma(z)_2 + \sigma(z)_3 + \dots + \sigma(z)_i = 1
$$

## Intuition

Suppose we have dataset:

|cgpa|iq|placement|
|:---:|:---:|:---:|
|-|-|0|
|-|-|1|
|-|-|2|

First, we will transform our data. The transformation will be **One Hot Encoder** and only be applied on output column.

So the data becomes:

|cgpa|iq|=0|=1|=2|
|:---:|:---:|:---:|:---:|:---:|
|-|-|1|0|0|
|-|-|0|1|0|
|-|-|0|0|1|

Here we have made the binary classifier for each class from multi-class classifier. So for `n` classes there will be `n` extra columns.

After that, we will create 3 dataset from the previous dataset.

So $D_1$ will be:

|cgpa|iq|=0|
|:---:|:---:|:---:|

So $D_2$ will be:

|cgpa|iq|=1|
|:---:|:---:|:---:|

So $D_3$ will be:

|cgpa|iq|=2|
|:---:|:---:|:---:|

Now we will train 3 seperate `LogisticRegression` models on their respective datasets. After training we will get 3 coefficients $w_1$, $w_2$ and $w_o$ for each of these models.

- For `model-1` we will get $w^{(0)}_1$, $w^{(0)}_2$, $w^{(0)}_o$.

- For `model-2` we will get $w^{(1)}_1$, $w^{(1)}_2$, $w^{(1)}_o$.

- For `model-3` we will get $w^{(2)}_1$, $w^{(2)}_2$, $w^{(2)}_o$.

After the model is trained, now comes the step of prediction.
Suppose we have data for prediction:

$$
[7, 70]
$$

First we will calculate the $z$ value for all the models. `M1` predicts for `0`, `M2` predicts for `1`, and `M3` predicts for `2`.

$$
z_1 = 7 \times w^{(0)}_1 + 70 \times w^{(0)}_2 + w^{(0)}_o
$$

$$
z_2 = 7 \times w^{(1)}_1 + 70 \times w^{(1)}_2 + w^{(1)}_o
$$

$$
z_3 = 7 \times w^{(2)}_1 + 70 \times w^{(2)}_2 + w^{(2)}_o
$$

After that we will apply softmax function:

First we will calculate the probability of `1`.

$$
\sigma(1) = 0.40
$$

First we will calculate the probability of `2`.

$$
\sigma(2) = 0.35
$$

First we will calculate the probability of `3`.

$$
\sigma(3) = 0.25
$$

So for this data the placement will be secured, becuase $\sigma(1)$ has greatest value among all.

This approach is not well for large dataset becuase training individual models for each class is slow. So we will change the loss function of logistic regression in a way that it will train a single model and we will get all values of coefficients.

## Loss Function

The loss function of logistic regression is changed to:

$$
L = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{k} y^{(i)}_k \log(\hat y^{(i)}_k)
$$

### Python Implementation

```python
model = LogisticRegression(multi_class="multinomial")
model.fit(X_train, y_train)
```