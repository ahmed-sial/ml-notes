# Gradient Boosting

As boosting algorithm is a ML algorithm that combines multiple small models and make one big model and those small models are added sequentially. The errors made by first model are informed to the next base model so that next model doesn't make them.

Gradient boosting is an ensemble machine learning technique that builds a powerful predictive model by combining multiple weaker models, typically decision trees. It uses an iterative process to correct the errors of previous models, with each new model focused on minimizing the loss function based on the residuals (errors) from the combined predictions of all prior models.

## Core Idea

Gradient Boosting works with both classification and regression problems. Here we will discuss regression problem. We will discuss the classic placement problem. The data looks like this:

|iq|cgpa|salary|
|-|-|-|
|90|8|3|
|100|7|4|
|110|6|8|
|120|9|6|
|80|5|3|

To get the understanding we will get three base models.

**Model 1:** In gradient boosting, the first model is not any ML algorithm like SVM, or decision tree. It is just the mean of target column. So when we give the dataset to our first model, the result from first model will always be a single number i.e. mean of target column. The reason for this will be dicussed later. Now a new column will be added to the dataset named `pred_1`, that is prediction of first model.

|iq|cgpa|salary|pred_1
|-|-|-|-|
|90|8|3|4.8|
|100|7|4|4.8|
|110|6|8|4.8|
|120|9|6|4.8|
|80|5|3|4.8|

**Model 2:** Now we have made our first model, it's time to train the second model. But first we have to know the perfomance or errors made by the first model, and to get the perfomance we need to have loss function that will tell us about the error made by model. Here the loss function we will use is called pseudo-residual:

$$
\text{pseudo-residual} = actual - prediction
$$

Now we will create pseudo-residual first:

|iq|cgpa|salary|pred_1|res_1
|-|-|-|-|-|
|90|8|3|4.8|-1.8|
|100|7|4|4.8|-0.8|
|110|6|8|4.8|3.2|
|120|9|6|4.8|1.2|
|80|5|3|4.8|-1.8|

So `res_1` is the error made by the first model on the original dataset. Now we will somehow pass these errors to next model. Our second/next model will be a decision tree (the reason for this is that it is proven theoritically that tree based algorithms give best result in gradient boosting, however we can use any algorithm).

So the second model will be decision tree, and the data given to it will be the original input columns `iq`, `cgpa`; and the output column would be `res_1` not `salary`. So actually, we want to predict the error when we give the input. If the model is able to predict the error, more easily we can easily predict salary. Now we have trained a simple decision tree on the dataset: `iq`, `cgpa`, `res_1`, and the output we got is as `pred_2`:

|iq|cgpa|salary|pred_1|res_1|pred_2|
|-|-|-|-|-|-|
|90|8|3|4.8|-1.8|-1.8|
|100|7|4|4.8|-0.8|-0.8
|110|6|8|4.8|3.2|3.2|
|120|9|6|4.8|1.2|1.2|
|80|5|3|4.8|-1.8|-1.8|

The data is less, so it looks like there is overfitting, but we will ignore this because we are just getting the understanding of working of algorithm.

Now suppose that we had only two models, so how will make prediction:

$$
pred = M1_{output} + M2_{output}
$$

As the prediction of `M1` will always be mean, and for second model the output of column is `pred_2`:

$$
pred = 4.8 + (-1.8) = 3
$$

So the predicted salary is three which is equal to actual salary. (Here the model is overfitting, so ignore it.)

|iq|cgpa|salary|final_pred|
|-|-|-|-|
|90|8|3|3|


Here we will make a small change into our `pred` formula so that it reduces overfitting:

$$
pred = M1_{output} + lr \times M2_{output}
$$

Where $lr$ is learning rate and its value is `0.1`.

Now if we make prediction according to new formula then it would be:

$$
pred = 4.8 + 0.1 \times (-1.8) = 4.7
$$

Now this prediction is not correct, so more model will be added to make the prediction correct by reducing error and getting close to acutal predition.

So in gradient boosting we reduce the output of every subsequent model by learing rate, and we take steps in right direction slowly.

This point will be understood when we train the next model.

**Model 3:** Now we will train model 3. Our data looks like this:

|iq|cgpa|salary|pred_1|res_1|pred_2|
|-|-|-|-|-|-|
|90|8|3|4.8|-1.8|-1.8|
|100|7|4|4.8|-0.8|-0.8
|110|6|8|4.8|3.2|3.2|
|120|9|6|4.8|1.2|1.2|
|80|5|3|4.8|-1.8|-1.8|

But before making model 3, we need to know the prediction of model 2 or in other terms the corrctness or error of model 2 like we calculate for model 1 when we were making model 2. So we will calculate pseudo-residual for model 2.

As the formula is:

$$
\text{pseudo-residual} = actual - prediction
$$

$$
\text{Where, prediction} = \text{output of previous model i.e. model 2}
$$

$$
\text{pseudo-residual} = actual - (M1_{output} + 0.1 \times M2_{output}) 
$$

So after calculating residual for model 2 the data looks like:

|iq|cgpa|salary|pred_1|res_1|pred_2|res_2|
|-|-|-|-|-|-|-|
|90|8|3|4.8|-1.8|-1.8|-1.62
|100|7|4|4.8|-0.8|-0.8|-0.72
|110|6|8|4.8|3.2|3.2|2.88
|120|9|6|4.8|1.2|1.2|1.08
|80|5|3|4.8|-1.8|-1.8|-1.62

Now, notice here that `res_2` is less than `res_1`. In ideal scenerio we want residual to be `0`. So the more models we add the residual approaches to `0`.

Now model 3 will also be a decision tree and the dataset for model 3 will be: `iq`, `cgpa`, `res_2`. So in a way, model 3 is calculating the combined error of model 1 and model 2. Again after training the decision tree, we get the new column `pred_3` as:

|iq|cgpa|salary|pred_1|res_1|pred_2|res_2|pred_3|
|-|-|-|-|-|-|-|-|
|90|8|3|4.8|-1.8|-1.8|-1.62|-1.62|
|100|7|4|4.8|-0.8|-0.8|-0.72|-0.72|
|110|6|8|4.8|3.2|3.2|2.88|2.88|
|120|9|6|4.8|1.2|1.2|1.08|1.08|
|80|5|3|4.8|-1.8|-1.8|-1.62|-1.62|

Now at this point the prediction for model 3 would be:

$$
pred = M1_{output} + (lr \times M2_{output} + lr \times M3_{output})
$$

Here the $lr$ must be same.

**NOTE:** When doing gradient descent, unlike adaboost where we use decision stumps, we use bigger decision trees where the `max_depth` has range of `[8, 32]`.

The point to keep in point is that all the boosting algorithms are stage-wise additive modelling.

Now first let's discuss what is actually additive modelling.

## AdaBoost Vs Gradient Boost

- **Max Leaf Nodes:** Adaboost has decision stumps whose `max_depth=1`, whereas Gradient Boost has `max_depth=[8, 32]`.

- **Learning rate and Weights:** In AdaBoost we use weights for each model, but in gradient boosting we use learning rate and is same for each model.

## Additive Modelling

Suppose we have a dataset that in not linear and is like curves. Now if our data is non-linear, we clearly doesn't apply linear regression because that will not give proper results. On the other hand, if we apply polynomial linear regression we have a problem, that is that when polynomial regression is applied our curve act weird at the edges of the curve which result is reduction in `r2 score` that is not desired. So the solution to this is additive modelling.

The concept of additive modelling is that, our non-linear data is basically a function. So to find that function we will break our problem into small pieces, i.e. we will deal big function by breaking into small functions.

So, our big function is actually sum of small functions:

$$
F(x)  = {f}_o(x) + {f}_1(x) + {f}_2(x) + \dots + {f}_n(x)
$$

This is mechanism that we follow in boosting. So summary would be:

Additive modelling is a statistical technique that models a dependent variable as a sum of individual, often non-linear, functions of each independent variable, rather than a simple linear combination, providing a balance between the interpretability of linear models and the flexibility of complex machine learning algorithms. These models allow for the visualization and analysis of each variable's independent contribution to the overall outcome, making them particularly useful for identifying non-linear relationships while retaining a degree of transparency.

## Gradient Boost Mathematically (For Regression)

Here is the algorithm mathematically, but we will understand it more later:

**Input:** training set $\{(x_i, y_i)\}_{i=1}^n$, a differentiable loss function $L(y, F(x))$, number of iterations $M$.

1. Initialize 
   $$
   f_0(x) = \arg \min_\gamma \sum_{i=1}^N L(y_i, \gamma).
   $$

2. For $m = 1$ to $M$:

   (a) For $i = 1, 2, \ldots, N$ compute
   $$
   r_{im} = - \left[ \frac{\partial L(y_i, f(x_i))}{\partial f(x_i)} \right]_{f = f_{m-1}}.
   $$

   (b) Fit a regression tree to the targets $r_{im}$ giving terminal regions $R_{jm}, \; j = 1, 2, \ldots, J_m$.

   (c) For $j = 1, 2, \ldots, J_m$ compute
   $$
   \gamma_{jm} = \arg \min_\gamma \sum_{x_i \in R_{jm}} L\big(y_i, f_{m-1}(x_i) + \gamma\big).
   $$

   (d) Update $f_m(x) = f_{m-1}(x) + \sum_{j=1}^{J_m} \gamma_{jm} I(x \in R_{jm}).$

3. Output $\hat{f}(x) = f_M(x).$

This is the complete gradient boost algorithm in pure mathematics form. Now let's discuss it in layman terms to get proper understanding.

1. Firstly the input is defined for the algorithm. The complex notation $\{(x_i, y_i)\}_{i=1}^n$ simply means training dataset. Here $x_i$ means all input columns and $y_i$ means output label and `n` is total number of samples.

2. Then there is differential loss function $L(y, F(x))$. We can use any loss function in gradient boosting, but the important point is that it should be differential. Here the term $F(x)$ in loss function is the model's function, which is output of model, so we can write it like $L(y, \hat y)$. Here we will use the loss function least square. The only difference is that the loss function we will be using will be multiplied by `2`. So,

$$
L(y, F(x)) = \frac{1}{2} \sum_{i = 1}^{n} (y_i - \hat y_i)^2
$$

Mulitplying with `2` is only for mathematical conveniance.

3. As we know that we want to find the relation between input and output data, so we want a function $y = {f}(x)$, but in boosting the main function is combination of smaller functions that make up a larger function.

$$
F(x) = {f}_o(x) + \boxed{{f}_1(x) + {f}_2(x) + \dots + {f}_n(x)}
$$

Where the boxed models or second function onwards are decision trees (because decision trees are also mathematical functions).

The first step of algorithm tells us to find ${f}_o(x)$. The mathematical term:

$$
f_0(x) = \arg \min_\gamma \sum_{i=1}^N L(y_i, \gamma).
$$

can also be written in terms of $\hat y$:

$$
f_o(x) = \arg \min_\gamma \frac{1}{2} \sum_{i = 1}^{n} (y_i - \gamma)^2
$$

This simply means that we want such value of $\gamma$ (gamma), so that the value of whole expressin is minimum. Actually it is optimization problem. We will differentiate the whole term in terms of $\gamma$ (gamma) and make is equal to `0`.

$$
\begin{aligned}
f_0(x) &= \arg\min_{\gamma} \frac{1}{2} \sum_{i=1}^m (y_i - \gamma)^2 \\[6pt]
\frac{d f_0(x)}{d\gamma} 
&= \frac{d}{d\gamma} \frac{1}{2} \sum_{i=1}^m (y_i - \gamma)^2 \\[6pt]
&= \frac{1}{2} \sum_{i=1}^m \frac{d}{d\gamma}(y_i - \gamma)^2 \\[6pt]
&= \sum_{i=1}^m (y_i - \gamma) \cdot \frac{d}{d\gamma}(y_i - \gamma) \\[6pt]
&= -\sum_{i=1}^m (y_i - \gamma) \\[6pt]
&= \sum_{i=1}^m (\gamma - y_i) = 0 \\[6pt]
\Rightarrow \quad \gamma &= \frac{1}{m} \sum_{i=1}^m y_i
\end{aligned}
$$

So gamma is the sum of all the output values divided by total number of values. So it's actually mean of output column. So we have proved why we take mean of output column as first model's prediction.

An important point to note is that since our loss function is least square that' why we got such value of $\gamma$, if we change our loss function the value of $\gamma$ would change.

4. Now comes the second step and has four sub-steps, which will run in loop for $M$ iterations. Apart from the first model all other models are same, i.e. decision trees, so that's why we are doing them in loop. If we run loop suppose `50` times then we will get `50` decision trees or sub-functions.

5. Now let's move to "step a" of step 2. In this step we will calculate the term $r_{im}$ for all the rows in data.

$$
r_{im} = - \left[ \frac{\partial L(y_i, f(x_i))}{\partial f(x_i)} \right]_{f = f_{m-1}}
$$

Here, $r$ is residual or called pseudo-residual in gradient boosting, $i$ represents row number and m represents the number of decision tree we are working on. So for every decision tree we have to calculate $r$ for every row. Now, suppose we are working on first decision tree, so $m = 1$

$$
r_{i1} = - \left[ \frac{\partial L(y_i, f(x_i))}{\partial f(x_i)} \right]_{f = f_{0}}
$$

Now we will calcuate this $r_{i1}$ for every row. The term $r_{i1}$ just simply means differentiation of loss function with respect to $f(x_i)$, so we will replace:

$$
\hat y = f(x_i)
$$

So,

$$
\begin{aligned}
{r}_{i1}
&= -\left[\frac{\partial}{\partial \hat{y}_i} L(y_i,\hat{y}_i)\right]_{f=f_0} \\[6pt]
&= -\left[\frac{\partial}{\partial \hat{y}_i}\,\frac{1}{2}(y_i-\hat{y}_i)^2\right]_{f=f_0} \\[6pt]
&= -\left[\frac{1}{2}\cdot 2\,(y_i-\hat{y}_i)\cdot(-1)\right]_{f=f_0} \\[6pt]
&= -\left[-(y_i-\hat{y}_i)\right]_{f=f_0} \\[6pt]
&= \left(y_i-\hat{y}_i\right)_{f=f_0}.
\end{aligned}
$$

Since $\hat{y}_i = f(x_i)$, at $f=f_0$ we get $\hat{y}_i = f_0(x_i)$, so the final result is

$$
{r}_{i1} = y_i - f_0(x_i).
$$

So for first row's redidual:

$$
r_{11} = y_1 - f_o(x_1)
$$

For second row:

$$
r_{21} = y_2 - f_o(x_2)
$$

and so on. These will be residuals for first decision tree.

6. Now we fill fit a regression tree for the each row $r_{im}$ and all input columns and rows known as $x_i$. Which means all original input columns and the residual will be given to the tree as output label, so that it will be able to predict the error for the first model as discuss in the core idea section.

Here a term is written called terminal region. Suppose we have a dataset as one input column and one output column. Then we train a decision tree on it. Now suppose the dataset is cut into two halves in between in graph. Now the left region of graph is called left terminal region and other right terminal region. So in algorithm it is written that when we train regression trees it will give us terminal regions and we will call them $R_{jm}$.

An important note is that decision tree makes terminal regions, and all those points that fall in particular decision tree are averaged as the output of that terminal region or subtree.

7. Now we will calculate the ouput of every terminal region or leaf by the formula:

$$
\gamma_{jm} = \arg \min_\gamma \sum_{x_i \in R_{jm}} L\big(y_i, f_{m-1}(x_i) + \gamma\big).
$$

Here we want such value of gamma so that the whole expression is minimum. Here the term $x_i \in R_{jm}$ means that we only have to take those $x_i$ values that fall in the region of $R_{jm}$.

*See the lecture video for reference.*

8. Now we have to calculate $f_1(x)$ as we are dealing with model 1 currently.

$$
f_1(x) = f_o(x) + dt1_{output}
$$

Similarly,

$$
f_2(x) = f_1(x) + dt2_{output}, \; \text{where } f_1(x) = f_o(x) + dt1_{ouput}
$$

and so on.

This is the mathematical explanation for gradient boosting for regression problems.

## Gradient Boost Mathematically (For Classification)

Here again the same algorithm will be followed as of regression. The only difference will be the loss function. In classification we will use `log_loss` as our loss function.

Let's understand this with a dataset.

|cgpa|iq|is_placed|
|:-:|:-:|:-:|
|6.82|118|0|
|6.32|125|1|
|5.39|99|1|
|5.50|106|1|
|6.39|148|0|
|9.13|148|1|
|7.17|147|1|
|7.72|72|0|

Here again we will make mulitple small datasets, and then we will combine them to make a big model.

Just like the regression case, the first model is the simplest model among all. First onwards all models are decision trees.

**Stage 1:** First let's train the first model which is simplest. Rather than calculating mean classification case, we will take `log(odds)`.

In `log(odds)`, we have formula

$$
\text{log(odds)} = \log_e \left( \frac{\text{no. of ones}}{\text{no. of zeros}}\right)
$$

So for our dataset, it would be:

$$
\text{log(odds)} = \log_e \left( \frac{5}{3}\right) = f_o(x)
$$

This is our first models prediction. Now the dataset will become:

|cgpa|iq|is_placed|pre1(log-odds)|
|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|
|6.32|125|1|0.510826|
|5.39|99|1|0.510826|
|5.50|106|1|0.510826|
|6.39|148|0|0.510826|
|9.13|148|1|0.510826|
|7.17|147|1|0.510826|
|7.72|72|0|0.510826|

Here we have a problem. We have calculated `log(odds)`, but going forward we will calculate residuals as we did in case of regression, and to calculate residuals we will use `is_placed` column, but `is_placed` column gives us the probability. So we can't used `is_placed` and `log(odds)` together for calculations.

So as a solution, we will calculate probabilities using `log(odds)`. The formula for it is:

$$
P = \frac{1}{1 + e^{-\text{log(odds)}}}
$$

So for our dataset:

$$
P = \frac{1}{1 + e^{-0.51}} = 0.625
$$

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|
|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|
|6.32|125|1|0.510826|0.625|
|5.39|99|1|0.510826|0.625|
|5.50|106|1|0.510826|0.625|
|6.39|148|0|0.510826|0.625|
|9.13|148|1|0.510826|0.625|
|7.17|147|1|0.510826|0.625|
|7.72|72|0|0.510826|0.625|

So no matter which sample we give our model, it will always give `0.625`. Since it is classification problem, so our output should be `1` or `0`. So we can set a threshold, like `0.5`, and all the probabilities greater than `0.5` are `1` and vice versa.

Now our model 1 is finished. We will give the errors made by model 1 to next model.

**Stage 2:** First we have to calculate the errors made by model 1, which is also called pseudo-residual. As the formula for residual is:

$$
\text{pseudo-residual} = y_i - f_o(x_i)
$$

It is previous model's prediction subtracted from actual prediction. So we will subtract `is_placed` and `pre1(prob)`,

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|res1|
|:-:|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|-0.625|
|6.32|125|1|0.510826|0.625|0.375|
|5.39|99|1|0.510826|0.625|0.375|
|5.50|106|1|0.510826|0.625|0.375|
|6.39|148|0|0.510826|0.625|-0.625|
|9.13|148|1|0.510826|0.625|0.375|
|7.17|147|1|0.510826|0.625|0.375|
|7.72|72|0|0.510826|0.625|-0.625|

Now we will train a decision tree that will be trained on the error of first model. So we will give `cgpa`, `iq` as input and `res1` as target column to decision tree. A point to keep in mind is that the tree we will train is actually regression tree, although we are working with classification problem, but regression tree is used because the target column `res1` is a number. Also the regression tree should be a weak learner.

Now suppose the regression tree is trained. so how will it make prediction or in other terms how the combined model consisting of model 1 and model 2 will make prediction?

The overall result will be combination of prediction of model 1 and model 2. The prediction of model 1 is `log(odds)` not probability (because we calculated probabilities from `log(odds)` only for residual, acutall prediction of model 1 is still `log(odds)`). Now we have to calculate how model 2 gives output. As in regression case, the output of decision tree is same as the leaf node's value of decision tree. But unfortunately, in case of classification there is a difference. Because we trained the whole decision tree on the base of residual `res1`, and residual is difference of probabilites, so the value of leaf nodes are actually probabilites. So we can't add the probabilites with the first model's prediction which is `log(odds)`. So we have to convert these decision tree leaf node's probabilities to `log(odds)`. So we have formula for it:

$$
\frac{\sum Residual}{\sum [PreviousProb \times (1 - PreviousProb)]}
$$

What this formula is saying is that, first we have to find the number of points falling in particular leaf node.

So we calculated a new column, that tells for each row that in which node it is falling.

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|res1|leaf_entry1|
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|-0.625|3|
|6.32|125|1|0.510826|0.625|0.375|1|
|5.39|99|1|0.510826|0.625|0.375|1|
|5.50|106|1|0.510826|0.625|0.375|1|
|6.39|148|0|0.510826|0.625|-0.625|4|
|9.13|148|1|0.510826|0.625|0.375|4|
|7.17|147|1|0.510826|0.625|0.375|4|
|7.72|72|0|0.510826|0.625|-0.625|3|

Let's calculate the `log(odds)` for node 3. We know that only 2 sample are falling in it.

$$
\frac{-0.625-0.625}{0.625(1-0.625) + 0.625(1-0.625)} = -2.66
$$

So for node 3 the `log(odds)` value is `-2.66`. Similarly for leaf node 1 it's `1.6`, and for node 4 it's `0.18`.

Let's calcualte the overall output by combining the ouput of model 1 and model 2.

So, we will calculate the overall ouput `log(odds)` value for each row. Let's calculate for row 1:

$$
0.51 + (-2.66) = -2.15
$$

Where `0.51` is first model's output and `-2.66` is second model's ouput (`log(odds)` calculated for each leaf node.). So we will do this for each row and this will give us the overall combined output for both model 1 and model 2.

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|res1|leaf_entry1|pred2(log-odds)|
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|-0.625|3|-2.159174|
|6.32|125|1|0.510826|0.625|0.375|1|2.110826|
|5.39|99|1|0.510826|0.625|0.375|1|2.110826|
|5.50|106|1|0.510826|0.625|0.375|1|2.110826|
|6.39|148|0|0.510826|0.625|-0.625|4|0.690826|
|9.13|148|1|0.510826|0.625|0.375|4|0.690826|
|7.17|147|1|0.510826|0.625|0.375|4|0.690826|
|7.72|72|0|0.510826|0.625|-0.625|3|-2.159174|

But all this time we are converting the `log(odds)` to probabilites so that we can calculate residuals. So we will calculate the probabilities for combined model 1 and model 2's output, i.e. `pre2(log-odds)` to calculate residuals. So the probabilities for it will be:

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|res1|leaf_entry1|pre2(log-odds)|pre2(prob)|
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|-0.625|3|-2.159174|0.103477|
|6.36|125|1|0.510826|0.625|0.375|1|2.110826|0.891951
|5.39|99|1|0.510826|0.625|0.375|1|2.110826|0.891951
|5.50|106|1|0.510826|0.625|0.375|1|2.110826|0.891951
|6.39|148|0|0.510826|0.625|-0.625|4|0.690826|0.666151|
|9.13|148|1|0.510826|0.625|0.375|4|0.690826|0.666151
|7.17|147|1|0.510826|0.625|0.375|4|0.690826|0.666151
|7.72|72|0|0.510826|0.625|-0.625|3|-2.159174|0.103477|

Here we can see that our probabilities have been improved from previous ones. Now it's time to add a third model but first we will calculate the error made by model 1 and model 2 combined or residual called `res2`.

$$
res = y - [f_o(x) + f_1(x)]
$$

or in other words subtracting `is_placed` and `pre2(prob)`.

|cgpa|iq|is_placed|pre1(log-odds)|pre1(prob)|res1|leaf_entry1|pre2(log-odds)|pre2(prob)|res2|
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|6.82|118|0|0.510826|0.625|-0.625|3|-2.159174|0.103477|-0.103477|
|6.36|125|1|0.510826|0.625|0.375|1|2.110826|0.891951|0.108049|
|5.39|99|1|0.510826|0.625|0.375|1|2.110826|0.891951|0.108049|
|5.50|106|1|0.510826|0.625|0.375|1|2.110826|0.891951|0.108049|
|6.39|148|0|0.510826|0.625|-0.625|4|0.690826|0.666151|-0.666151|
|9.13|148|1|0.510826|0.625|0.375|4|0.690826|0.666151|0.333849|
|7.17|147|1|0.510826|0.625|0.375|4|0.690826|0.666151|0.333849|
|7.72|72|0|0.510826|0.625|-0.625|3|-2.159174|0.103477|-0.103477|

Here we can see that our residuals are gradually approaching zero. If the jumping towards zero is large we can use learning rate concept. We can muliply the second models output with learning rate.

Now we will again tran another decision tree by giving it `iq`, `cgpa` as input columns and `res2` as target column.

Now let's see how to make predictions. Suppose we have a sample `[7.2, 100]` and we will predict it's output.

First we will give it to model 1 which will give us only `0.51`. Then the sample point is given to model 2 which is decision tree and result is based on if-else and the result for it will be the `log(odds)` value we calcuated for each leaf node, and same for other decision trees, so

$$
0.51 + (-2.66) + 1.56 = -0.59
$$

So `-0.59` is the log-odds and now we will calculate probabilities from it, which is `0.35`, and then we can make predictions based on threshold.