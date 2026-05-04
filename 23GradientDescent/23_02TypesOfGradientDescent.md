# Types of Gradient Descent

## Batch Gradient Descent

Batch gradient descent (BGD) is a machine learning optimization algorithm that updates model parameters by computing the gradient of the cost function using the entire training dataset in each iteration. While it offers stable convergence and an accurate gradient estimate, its main drawbacks are high memory requirements and slow processing for large datasets. This makes BGD well-suited for smaller datasets or when a powerful, memory-rich computing environment is available.

In the previous lecture, we acutally looked into batch gradient descent.

Now we will discuss batch gradient descent in `n` dimensions.

!["Batch Gradient Descent 01"](./batch_gradient_descent_01.jpeg)
!["Batch Gradient Descent 02"](./batch_gradient_descent_02.jpeg)
!["Batch Gradient Descent 03"](./batch_gradient_descent_03.jpeg)
!["Batch Gradient Descent 04"](./batch_gradient_descent_04.jpeg)
!["Batch Gradient Descent 05"](./batch_gradient_descent_05.jpeg)

### Problem with Batch Gradient Descent

The problem with BGD is that if we want to calculate the coefficients of batch gradient descent, when we have to calculate the derivative of loss function with respect to every coefficient (`B1, B2, B3..Bn`).

Now if we take a look into the derivative formula, there is a summation sign from `1` upto `n` which means that we have to calculate the derivative of `n` terms. This is how the batch GD uses the whole dataset to make a single update of the coefficient and intercept values.

Suppose our data has `1000` rows and `5` input columns. So, for `5` input columns we will have `6` coefficients. Also, the epoch is `50`. So, what we are doing in each epoch is that we are taking `1000` derivatives for each coefficient, then for `6` coefficients we will do `6000` derivatives, and `6000 * 50 = 300000`, approximately `30 lacs` derivatives should be done.

## Stochastic Gradient Descent

Unlike batch gradient descent, stochastic gradient descent uses only one row or sample to update the values of coefficient and intercept at each epoch, so if we have `n` samples in our dataset then in each epoch the values of coefficient and intercept are updated `n` times. Because of these frequent updates, we converge quickly and there is also less need of epochs.

In stochastic GD, the selection of rows is at random rather than sequantial. There will be random-ness in the solution (which has its benefits).

*(If the no. of epochs is constant, suppose 100 then the faster between batch and stochastic will be batch, because in batch we will update the values `100` times across all epochs, whereas in stochastic the value will be update `100*n` times).*

### When to use Stochastic GD?

- When we have big data
- When the loss function is non-convex function (because it is capable of finding global minima when learning rate is properly monitered).

In stochastic GD, there is another problem. When it is near convergence, rather than stabilizing like batch GD, it still fluctuates and has randomness. To solve this we have learning schedules.

### Learning Schedules

A learning schedule (also called a learning rate schedule) is a strategy for changing the learning rate (𝛼) during the training process of gradient descent instead of keeping it fixed.

**Why do we need a learning schedule?**

- If the learning rate is too large, the algorithm may overshoot and never converge.
- If it is too small, training becomes very slow and can get stuck in local minima.
- A schedule allows us to start with a larger learning rate (for faster progress in the beginning) and then gradually reduce it (for finer convergence near the minimum).

**Types of learning schedules**

!["Time Based Decay"](./time_based_decay.png)
!["Step Based Decay"](./step_decay.png)
!["Exponential Decay"](./exponental_decay.png)
!["Exponential Decay"](./exponental_decay.png)
!["Inverse Decay"](./inverse_decay.png)

## Mini-Batch Gradient Descent


In Mini-Batch Gradient Descent, we split the dataset into smaller groups called mini-batches.
- Suppose the dataset has n rows (training examples).
- We choose a batch size (b), which determines how many rows go into each mini-batch.
- The number of batches in one epoch will be:

$$m = \frac{n}{b}$$


(if n is not divisible by 𝑏 b, the last batch will have fewer rows).

During one epoch:
- The algorithm processes all m batches, one after another.
- For each batch, we compute the gradient (using only that batch’s data) and update the model parameters (weights + intercept).
- So, in one epoch, the number of updates = m.

Example:

- Dataset has 1000 rows.

- Batch size = 100.

- Number of batches = $1000/100=10.$

In one epoch, the model will perform 10 updates (one update per batch).

After all 10 batches are processed, we’ve completed 1 epoch.

If we train for, say, 50 epochs, the total number of updates will be $50*10=500$ updates.

- If there are `n` rows:
  - and if batch size = `n` -> then it is batch GD, 1 update per epoch. 
  - and if batch size = `1` -> then it is stochastic GD, n updates per epoch.