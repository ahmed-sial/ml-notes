# Bias-Variance Tradeoff

Bias-Variance Tradeoff is a fundamental concept in machine learning that deals with the balance between model bias and variance. In simpler terms, it refers to the tradeoff between a model's ability to accurately represent the underlying data patterns (low bias) and its susceptibility to fluctuations with changes in the training data (high variance).

## What is Bias?

The bias is known as the difference between the prediction of the values by the machine learning model and the correct value. Being high in biasing gives a large error in training as well as testing data. It recommended that an algorithm should always be low-biased to avoid the problem of underfitting. By high bias, the data predicted is in a straight line format, thus not fitting accurately in the data in the data set. Such fitting is known as the underfitting of Data. This happens when the hypothesis is too simple or linear in nature. Refer to the graph given below for an example of such a situation.

!["High Bias"](./high_bias.jpg)

## What is Variance?

The variability of model prediction for a given data point which tells us the spread of our data is called the variance of the model. The model with high variance has a very complex fit to the training data and thus is not able to fit accurately on the data which it hasn’t seen before. As a result, such models perform very well on training data but have high error rates on test data. When a model is high on variance, it is then said to as Overfitting of Data. Overfitting is fitting the training set accurately via complex curve and high order hypothesis but is not the solution as the error with unseen data is high. While training a data model variance should be kept low. The high variance data looks as follows.

!["High Variance"](./high_var.jpg)


## Bias-Variance Tradeoff

If the algorithm is too simple (hypothesis with linear equation) then it may be on high bias and low variance condition and thus is error-prone. If algorithms fit too complex (hypothesis with high degree equation) then it may be on high variance and low bias. In the latter condition, the new entries will not perform well. Well, there is something between both of these conditions, known as a Trade-off or Bias Variance Trade-off. This tradeoff in complexity is why there is a tradeoff between bias and variance. An algorithm can’t be more complex and less complex at the same time. For the graph, the perfect tradeoff will be like this.

!["Tradeoff"](./tradeoff.jpg)

Here are the most famous methods to find the sweet spot for our model, i.e. low variance and low bias:

- Regularization
- Bagging
- Boosting

## TL; DR

### Bias

In simple terms, the inablity of model to capture the underlying relation in training data in known as bias.

### Variance 

Variance is difference of fits in different datasets. Suppose we have two dataset, one for training and one for testing. Now, suppose that on training data the error is `10` and on testing data the error is `100`. So the difference of errors is `90` which high variability.