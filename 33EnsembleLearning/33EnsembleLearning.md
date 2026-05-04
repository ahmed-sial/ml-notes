# Ensemble Learning

Ensemble learning in machine learning is a powerful technique that combines multiple individual models, called base learners, to produce a more accurate and robust overall model than any single model could achieve alone. By aggregating predictions from diverse models, ensemble methods help reduce overfitting and bias, improving generalization ability and prediction performance across various applications, from medical diagnosis to image recognition.

## Wisdom of Crowd

Is ensemble learning based on wisdom of crowd?

Yes, ensemble learning is directly based on the principle of the "wisdom of the crowd". This principle suggests that a collective decision or average from a diverse group of individuals is often more accurate and reliable than any single individual's judgment. Similarly, ensemble learning combines the outputs of multiple individual models (the "crowd") to produce a more robust and accurate final prediction than any single model could achieve alone. 

## Core Idea

Every ML problem has two main stages:

- Training
- Prediction

The training stage will be discussed later when we will deal with types of ensemble learning.

For now, we will discuss prediction stage.

Suppose we have an ensemble learning model (collection of smaller models)

$$
\begin{array}{c}
   \boxed{\boxed{M_1} \qquad \boxed{M_2} \qquad \boxed{M_3} \qquad \dots \qquad \boxed{M_n}} \\
   \text{Ensemble Learning Model}
\end{array}
$$

Now the thing that we have to ensure is:

- All the base model from $M_1 \dots M_n$ should be different.

Having different models has two meanings:

- One is that literally the models are different, one is Linear Regression, other is SVM and so on.
- Other is that keep all the algorithms/base models same, suppose Linear Regression, but feed the different data to each base model, Linear Regression in this case.

Now suppose after training of ensemble model, we give a query point.

- If it is a classification problem, the query point is given to each base model (as each base model is an individual model that can make prediction on its own). After each model makes its own prediction. Suppose we have 5 models, in which 2 say yes and 3 say no. Then the majority count rule will be applied here. That class will be selected in whom majority count rule will favour.

- In case of regression problem, a number will be returned by each base model. So the ensemble model will take mean of all the predictions made by the base models and gives the final result.

## Types of Ensemble Learning

- Voting Ensemble
- Bagging

    - Random Forest

- Boosting

    - AdaBoost
    - Gradient Boosting
    - XgBoost

- Stacking

## Disadvantages

- More computational cost

## Advantages

- Improvement in perfomance
- Reduces Bias and Variance
- Robustness