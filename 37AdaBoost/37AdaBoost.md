# AdaBoost

AdaBoost, or Adaptive Boosting, is a stage-wise additive method and a powerful ensemble machine learning algorithm that combines multiple "weak" classifiers, like decision stumps, into a single "strong" classifier. It works by iteratively training models in series, with each subsequent model focusing on misclassified data points from the previous ones by assigning them higher weights. This adaptive learning process boosts the performance of the overall model, making AdaBoost effective for classification tasks.

Some important terms before understanding AdaBoost more:

- **Weak Learners:** is a machine learning model whose accuracy is very less, close to or just over 50%.
- **Decision Stumps:** are actually types of weak learners. Decision Stumps are such decision trees whose maximum depth is `1`. So definitly it's a weak learner. In decision stumps we can make only split on the graph as maximum depth is set to `1`. Let's understand this with an example. Suppose we have dataset like this:

|cgpa|iq|placement|
|---|---|---|
|5.4|4.3|1|
|3.4|8.3|0|
|2.4|8.3|0|
|1.4|9.3|1|

So the graph for it would be like this:

For `iq` only these splits are possible:

!["AdaBoost 01"](./adaboost_01.png)

For `cgpa` only these splits are possible:

!["AdaBoost 02"](./adaboost_02.png)

Now from these splits, we will choose those splits for which the entropy is maximum reduced, or maximum information gain is achieved.

We can use any weak learner in AdaBoost, but `99%` when dealing with AdaBoost we use decision stumps as weak learners, because it gives best results and are easy to visualize.

- **+1 and -1:** Generally, when dealing with binary classification problems we come across target labels like 1 or 0, but in Adaboost they are `+1` or `-1`.

## Working (Geomtrically)

We will understand the working of adaboost with the help of example. Suppose we have a dataset consisting of columns `cgpa`, `iq`, `placement`.

Suppose we have dataset like this.

!["AdaBoost 03"](./adaboost_03.png)

First we will set a decision stumps on the dataset. It can be anyone, like discussed earlier, but we will chose that decision stump for which entropy is reduced at it's max.

Suppse we make a decision stump like this:

!["AdaBoost 04"](./adaboost_04.png)

Now, if we take a look into the result we can see that the three blue points are in red region and are misclassified, they should be in blue region. The work of first decision stump is done and now we will tell the next decision stump about the error made by first stump so that it can handle those errored point correctly. When we give those points to next stump, we increase the weightage or importance of those points so that next stump will focus on these points more. The focus is increased on these points by a technique known as upsampling. Now before going to next stump, we give a particular weight to the current decision stump based on errors it made which means how much importance will be given to this model prediction when making final prediction.

Now after that, we will make another decision stumps. Suppose the decision stumps that give maximum reduction in entropy is like this:

!["AdaBoost 05"](./adaboost_05.png)

If we see in the picture, the new decision stump is making correct prediction about the previously mis-classified blue points, but it made error on the two red points. So we will upsample those red points and give to next decision stump, and depending on its perfomance we will calculate its weight.

This is the process that will be repeated.

After this process we will combine all our decision stumps based on this formula:

$$
A = sign(a_1 \times h1(x) + a_2 \times h2(x) + \dots + a_n \times hn(x))
$$

Here, $sign$ tells that if prediction is positive then it will be **+1**, and if negative then **-1**.

## Working (Mathematically)

Let's understand this with an example:

|x1|x2|y|
|-|-|-|
|3|7|1|
|2|9|0|
|1|4|1|
|9|8|0|
|3|7|0|

Here `n = 5`, total number of rows.

**Step 1:** Assign weights to each rows. At start the weight of all the rows should be same and their sum should be equal to `1`. To calcualte weight assign each row weight of $\frac{1}{n}$ i.e. in this case 0.2. So weight for each row:

$$
W = \frac{1}{n}
$$

Now another column will be added to the dataset named as `weight`.

|x1|x2|y|weight|
|-|-|-|-|
|3|7|1|0.2|
|2|9|0|0.2|
|1|4|1|0.2|
|9|8|0|0.2|
|3|7|0|0.2|

**Step 2:** Now we will train a decision tree on this new dataset, and that decision tree will be decision stump (`max_depth=1`) and for that information gain is maximum. Suppose we have trained that decision stump.

**Step 3:** Now we will check the correctness of that train stump, let's call it `M1`, the dataset, so we will calculate `y_pred` for it. Suppose the prediction is like this:

|x1|x2|y|y_pred|weight|
|-|-|-|-|-|
|3|7|1|1|0.2|
|2|9|0|1|0.2|
|1|4|1|0|0.2|
|9|8|0|0|0.2|
|3|7|0|0|0.2|

If we take a look all the predictions are correct except the second and third one.

**Step 4:** Now we will calcualte the weight of the model or $\alpha$ of the model. The weight will depend on the error rate of the model. Error rate is the errors made by the model on that particular data. If error is more, then less weight will be assigned and vice versa.

We can plot the graph between weight ($\alpha$) and error as:

!["AdaBoost 06"](./adaboost_06.png)

To calculate $\alpha$ we have formula:

$$
\alpha = \frac{1}{2} \ln(\frac{1 - error}{error})
$$
Here,

**Error is the sum of weights of all the rows that were misclassified.**

$$
error = \sum \text{weight of misclassified row}
$$

So, in our example we have 2 rows that are misclassified. We will take their weights and add them.


$$
error = 0.2 + 0.2 = 0.4
$$

Now let's calcualte $\alpha_1$:

$$
\alpha_1 = \frac{1}{2}\ln(\frac{1-0.4}{0.4}) = 0.20
$$

Now we have calcualated the weight of our first decision stump.

**Step 5:** Now the working of first stump is completed. Now we will send the errors made by first stump to next stump by upsampling those errors or points. To tell the next stump to focus on those misclassified more, we will increase the weightage of those rows, and decrease the weights of correctly classified points.

So now goal is to:

**Increase the weight of mis-classified points and decrease weights of correctly classfified points.**

Here we are boosting the weights of misclassified points.

The formula for changing the weights are as follows:

**Misclassified points:**

$$
W_{new} = W_{current} \times e^{\alpha_1}
$$

**Correclty Classified points:**

$$
W_{new} = W_{current} \times e^{-\alpha_1}
$$

Now let's calculate the updated weights:

|x1|x2|y|y_pred|weight|updated|
|-|-|-|-|-|-|
|3|7|1|1|0.2|0.16|
|2|9|0|1|0.2|0.24|
|1|4|1|0|0.2|0.24|
|9|8|0|0|0.2|0.16|
|3|7|0|0|0.2|0.16|

There is slight problem here in calculating weights, if we add the update weights, the sum is not equal to `1`, its `0.96`. So, to make sure the sum is equal to `1`, we will normalize it by dividing every weight with `0.96`. After that the new weights will be,

|x1|x2|y|y_pred|weight|updated|normalized|
|-|-|-|-|-|-|-|
|3|7|1|1|0.2|0.16|0.166|
|2|9|0|1|0.2|0.24|0.25|
|1|4|1|0|0.2|0.24|0.25|
|9|8|0|0|0.2|0.16|0.166|
|3|7|0|0|0.2|0.16|0.166|

**Step 6:** Now we will do most important step, called upsampling, where we will tell the next stump about the current error caused by the current stump.

To achieve upsampling, first we will make ranges depending on the weights.

|x1|x2|y|weight|range|
|-|-|-|-|-|
|3|7|1|0.166|0 - 0.166
|2|9|0|0.25|0.166 - 0.416
|1|4|1|0.25|0.416 - 0.666
|9|8|0|0.166|0.666 - 0.832
|3|7|0|0.166|0.832 - 1.0

Now we will generate random numbers between `[0, 1]` five times. Suppose those number are `0.13`, `0.43`, `0.62`, `0.50`, `0.80`. Now we will find that in which range each of the random number is falling into, the range these random numbers are falling into, we will pick those rows for next stump.

|random_no|range_no|
|-|-|
0.13|1
0.43|3
0.62|3
0.50|3
0.80|4

So now we will create completely new dataset that contains only those new selected rows by random numbers. Because of this technique the quantity of `3` is more, or its weightage is increased. The idea for this type of selection is that since we are selecting the rows based on the ranges, so the chance of those rows increase where range is greater. This whole technique is called upsampling.

Now the new dataset will consist of those newly selected rows.