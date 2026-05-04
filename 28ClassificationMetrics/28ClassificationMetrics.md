# Classification Metrics

Classification metrics are used to evaluate the performance of machine learning models that categorize data into distinct classes.

## Accuracy (Binary Classification)

Suppose we have prediction of test set as follows:

|Sr.no| Actual Label | Logistic Regression Prediction | Decision Tree Prediction |
|:---:|:---:|:---:|:---:|
|1|1|1|1|
|2|0|1|1|
|3|0|0|0|
|4|0|0|0|
|5|1|1|1|
|6|1|1|1|
|7|0|0|0|
|8|0|0|0|
|9|0|0|0|
|10|1|1|1|

Now, the question is that which model is performing better by looking at above table.

The simple answer is to count the number of errors made by the both models.

**Formula**

$$
\text{Accuracy} = \frac{\text{Number of Correct Predictions}}{\text{Total Number of Predictions}}
$$

So in the above example the accuracy of logistic regression is `80%` and for decision tree it's `90%`. So DT is performing better than LR in this problem. 

*Accuracy score is a metric in which we can get a sense of performance for our model in absolute sense, and we can compare the model with other model using accuracy score.*

## Accuracy (Multi-class Classification)

Here, nothing is different. We count the number of correct prediction and divide by total predictions. Every thing is same as of binary classification.

### How much accuracy is good?

The correct answer to this question is "It depends on the problem".

Suppose we have a model that predicts cancer from images. Now if the accuracy of model comes out to be `99%`, it is **bad**. The reason is that if we have `100` patients the model will predict `99` of them correct, but what about the remaining `1`. What if that patient has cancer and model predicts no cancer. Here we are risking the persons life.

### Problem with Accuracy

If accuracy tells about the correct predictions, it doesn't tell about the type of incorrect prediction. If model has `90%` accuracy, then `10%` are the errors made by the model. So accuracy will not tell us what is type of those `10%` errors.

To solve this problem, we have confusion matrix.

## Confusion Matrix

A confusion matrix is a table used to evaluate the performance of a classification model. It summarizes the model's predictions on a set of test data against the known actual outcomes, providing a breakdown of correct and incorrect predictions for each class.
$$
\begin{array}{c|c|c}
& \textbf{Predicted 1} & \textbf{Predicted 0} \\ \hline
\textbf{Actual 1} & \text{TP} & \text{FN} \\ \hline
\textbf{Actual 0} & \text{FP} & \text{TN}
\end{array}
$$

Where TP -> True Positive, FN -> False Negative, FP -> False Positive, TN -> True Negative. All of them are made of two words. The first word comes from actual prediction, and second word from prediction of model.

If we have True Positive, it means the actual outcome is `True` or `1`, and model prediction `True` or `1`.

We can also calculate accuracy score from confusion matrix, but reverse is not true.
$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

### Type-1 Error (Binary Classification)

If we have a confusion matrix, then the **number of false positives** is the **type-1 error**.

### Type-2 Error (Binary Classification)

If we have a confusion matrix, then the **number of false negatives** is the **type-2 error**.

We can also make confusion matrix for multi-class classification. The size of matrix depends on the number of classes. If `n` classes then `nxn` matrix.

For 3 classes (A, B, C):

$$
\begin{array}{c|c|c|c}
 & \quad \textbf{Pred A} \quad & \quad \textbf{Pred B} \quad & \quad \textbf{Pred C} \quad \\ \hline
\textbf{Actual A} & n_{AA} & n_{AB} & n_{AC} \\[6pt] \hline
\textbf{Actual B} & n_{BA} & n_{BB} & n_{BC} \\[6pt] \hline
\textbf{Actual C} & n_{CA} & n_{CB} & n_{CC}
\end{array}
$$

For k-classes:

$$
\begin{array}{c|c|c|c|c}
 & \textbf{Pred 1} & \textbf{Pred 2} & \cdots & \textbf{Pred k} \\ \hline
\textbf{Actual 1} & n_{11} & n_{12} & \cdots & n_{1k} \\ \hline
\textbf{Actual 2} & n_{21} & n_{22} & \cdots & n_{2k} \\ \hline
\vdots & \vdots & \vdots & \ddots & \vdots \\ \hline
\textbf{Actual k} & n_{k1} & n_{k2} & \cdots & n_{kk}
\end{array}
$$

###  Type-1 Error (Multi-Class Classification)

###  Type-2 Error (Multi-Class Classification)

## When is accuracy misleading?

When our data is imbalanced, in that case the accuracy is misleading. Like we have binary classification, true or false. If there are `900` true instances and `100` false instances, then obviously the dataset is imbalanced.

Suppose we model to detect terriorists in airports. In our model, let's suppose we have written that no one is terrorist. So let's understand it more by confusion matrix:

$$
\begin{array}{c|c|c}
& \textbf{Predicted 1} & \textbf{Predicted 0} \\ \hline
\textbf{Actual 1} & 0 & 1 \\ \hline
\textbf{Actual 0} & 0 & 99999
\end{array}
$$

So according to this confusion matrix our accuracy is `99.99%` which is misleading. So sometimes accuracy is not the correct matrix to use.

So to solve this problem we have precision and recall metrics as discussed below.

## Precision

In machine learning, precision measures the correctness of positive predictions made by a model, calculated as the number of true positives (correctly predicted positive cases) divided by the total number of positive predictions (true positives + false positives). It's a key metric for classification problems, indicating the model's accuracy when it identifies something as belonging to the positive class, and is crucial in scenarios where false positives are costly, such as spam detection, or,

**What proportion of Predicted Positives is Truly Positive.**

Suppose we have tasked two persons to make a spam classifier model. The result are as:

**First Confusion Matrix**

|               | Sent to Spam | Not sent to Spam |
|---------------|--------------|------------------|
| **Spam**      | 100          | 170              |
| **Not Spam**  | 30           | 700              |


**Second Confusion Matrix**

|               | Sent to Spam | Not sent to Spam |
|---------------|--------------|------------------|
| **Spam**      | 100          | 190              |
| **Not Spam**  | 10           | 700              |

Now which of them is suitable for deploying? Here the accuracies of both are same.

If we take a look on False Positives and False Negatives:

$$
FP_A > FP_B
$$
j
Also, 

$$
FN_A < FN_B
$$

Now, which of them is worse?

Suppose you have got an email from company for offer letter. If that email is not spam and model predicts spam, it is a problem. So, in this case FP error is more dangerous. So second model is more preferrable. Because in that model the more dangerous error is less.

**Formula**

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

## Recall

In machine learning, recall (also called sensitivity or true positive rate) measures a model's ability to identify all relevant instances of a positive class, calculated as True Positives / (True Positives + False Negatives). It's a crucial metric when minimizing false negatives (missing actual positive cases) is more important than minimizing false positives (incorrectly flagging negative cases), such as in medical diagnoses or fraud detection, where missing a true positive can have severe consequences, or,

**What proportion of actual Positives are correctly classified.**

Suppose we have tasked again two persons to make a cancer detection classifier model. The result are as:

**First Confusion Matrix**

|               | Cancer Detected | Not Detected  |
|---------------|--------------|------------------|
| **Has Cancer**| 1000          | 200             |
| **No Cancer** | 800           | 8000            |


**Second Confusion Matrix**

|               | Cancer Detected | Not Detected  |
|---------------|--------------|------------------|
| **Has Cancer**| 1000          | 500             |
| **No Cancer** | 500           | 8000            |

Here again the accuracies are same. Here unlike the previous example, the False Negative is more dangerous, because the person with cancer is detected to not having a cancer. Here the first model is better.

**Formula**

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

**NOTE**: *If there are more type-1 errors then high precision model is more preferrable, and if model has more type-2 errors then high recall model is preferrable.*

## F-1 Score

There are certain cases where it is hard to identify whether Type-1 errors are more problematic or Type-2 errors are more problematic. For example a binary classifier predictor classifying cats and dogs. Here it is hard to distinguish that whether Type-1 error is dangerous or Type-2 error. We can't say that this model is high precision or high recall. So in cases like these we have to see both, precision and recall.

There is a tradeoff between precision and recall.

$$
\text{Precision} \propto \frac{1}{\text{Recall}}
$$

Analysing both these metrics is difficult, so a third metric is introduced known as F-1 Score.

F-1 Score is combination of precision and recall, or, we can say that we take the average of precision and recall, and this average is harmonic mean.

**Formula**

$$
F1 = \frac{2PR}{P + R}
$$

Harmonic mean is a mean that always tilts or shifts towards lower side. HM penalizes if any, precision or recall is less. So if precsion or recall is less, F-1 score will be less.

## Multi-class Precision and Recall

When we calculate precision and recall for binary classification, our main goal is on the positive class. But we can also see the results for negative class:

```python
precision_score(y_test, y_pred, average=None)
```

Here we will get, for example, `[0.9234, 0.7712]`, where `0` index is for negative class and `1` index is for positive class. So our focus will be on `0.7712`.

So recall and precision is calculated for all classes but in case of binary classification, only positive class is focused.

Now to calculate the precision and recall for multi-class data, we can take the following example:

| **Actual \ Predicted** | **Dog** | **Cat** | **Rabbit** | **Total** |
|-------------------------|---------|---------|------------|-----------|
| **Dog**                |   25    |    5    |    10      |    40     |
| **Cat**                |    0    |   30    |     4      |    34     |
| **Rabbit**             |    4    |   10    |    20      |    34     |
| **Total**              |   29    |   45    |    34      |   108     |

Here the results show us that actually there are 40 dogs and model predicted 29 of them and so on.

### Precision

To calculate precision, first we will calculate precision for all the classes individually, i.e. $P_{dog}$, $P_{cat}$, $P_{rabbit}$

So, after calculating we have:

$$
P_{dog} = 0.86
$$

$$
P_{cat} = 0.66
$$

$$
P_{rabbit} = 0.58
$$

Now we have to calculate combined precision. There are two ways to calculate the combined precision:

- **Macro Precision:** Take the average of all the classes. So from above example it will be 
$$
\frac{0.86 + 0.66 + 0.58}{3} = 0.70
$$

Macro precision should be used when the data is balanced.
- **Weighted Precision:** Multiply each precision value with the weight of each class.
$$
\frac{40}{108} \times 0.86 + \frac{34}{108} \times 0.66 + \frac{34}{108} \times 0.58 = 0.71
$$
Weighted precision should be used when the data is imbalanced.

### Recall

It has the same procedure as of precision for multi-class. First calculate individually, then combine using macro recall or weighted recall.

### F1-Score 

It has the same procedure as of precision and recall for multi-class. First calculate individually, then combine using macro or weighted F1-Sore .

```python
## average = ["macro", "weighted"]
recall_score(y_test, y_pred, average="macro")
precision_score(y_test, y_pred, average="macro")
f1_score(y_test, y_pred, average="macro")
```

To calculate everything in one go:

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```