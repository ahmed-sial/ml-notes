# Gradient Descent

Gradient descent is a method for unconstrained mathematical optimization. It is a first-order iterative algorithm for minimizing a differentiable multivariate function.

The idea is to take repeated steps in the opposite direction of the gradient (or approximate gradient) of the function at the current point, because this is the direction of steepest descent. Conversely, stepping in the direction of the gradient will lead to a trajectory that maximizes that function; the procedure is then known as gradient ascent. It is particularly useful in machine learning for minimizing the cost or loss function. Gradient descent should not be confused with local search algorithms, although both are iterative methods for optimization.

Gradient descent is a general algorithm that not only applies to linear regression, but to others also.

## Explanation


## Effect of loss function on GD
!["Gradient Descent Image 1"](./GradientDescent_1.jpg)
!["Gradient Descent Image 2"](./GradientDescent_2.jpg)
!["Gradient Descent Image 3"](./GradientDescent_3.jpg)
!["Gradient Descent Image 4"](./GradientDescent_4.jpg)
!["Gradient Descent Image 5"](./GradientDescent_5.jpg)
!["Gradient Descent Image 6"](./GradientDescent_6.jpg)
!["Gradient Descent Image 7"](./GradientDescent_7.jpg)
!["Gradient Descent Image 8"](./GradientDescent_8.jpg)
!["Gradient Descent Image 9"](./GradientDescent_9.jpg)
!["Gradient Descent Image 10"](./GradientDescent_10.jpg)
!["Gradient Descent Image 11"](./GradientDescent_11.jpg)
!["Gradient Descent Image 12"](./GradientDescent_12.jpg)
#### 1. Convex Loss Functions

- **Shape:** A convex bowl (e.g., Mean Squared Error for linear regression).
- **Effect:**
    - Only one global minimum exists.
    - Gradient descent is guaranteed to converge (if the learning rate is appropriate).
    - No risk of getting stuck in local minima.

**Example:** Linear regression with squared error.

#### 2. Non-Convex Loss Functions

- **Shape:** Bumpy with many valleys, hills, and flat regions (e.g., neural networks with many layers).

- **Effect:**

  - Multiple local minima exist — gradient descent may stop at a local minimum instead of the global one.
  - Saddle points (flat regions where gradient ≈ 0 but not a min/max) can slow down training.
  - Optimization becomes harder; techniques like momentum, Adam, or learning rate schedules are used to escape poor minima.

**Example:** Deep neural networks (cross-entropy loss with nonlinear activations).

#### 3. Smooth vs. Non-Smooth Loss

- Smooth loss (e.g., squared error, cross-entropy):
  - Gradient descent works nicely since gradients exist everywhere.
- Non-smooth loss (e.g., hinge loss in SVMs, L1 regularization):
    - Gradient isn’t well-defined at some points → use subgradient methods instead of vanilla gradient descent.

#### 4. Strongly Convex vs. Weakly Convex

- Strongly convex → steeper curves → faster convergence.
- Weakly convex → flatter regions → slower convergence, small gradients → might need smaller learning rates.

## Effect of data function on GD

#### 1. Size of Data

- Small dataset:
    - Loss surface may be noisy (not representative of true distribution).
    - Gradient descent might overfit quickly.
- Large dataset:
    - Loss surface is smoother and closer to the “true” function.
    - Gradient descent converges more reliably.
    - But computing gradients on all data is expensive → leads to mini-batch / stochastic gradient descent.

#### 2. Quality of Data

- Noisy data:
    - Adds random fluctuations to the loss surface → gradients point in inconsistent directions.
    - Can cause oscillations or slow convergence.

- Clean data:
    - Produces smoother gradients → faster, more stable descent.

#### 3. Feature Scaling

- If features are on different scales (e.g., one feature in [0,1], another in [0,1000]):
    - Loss contours become stretched ellipses.
    - Gradient descent zigzags slowly toward the minimum.

    - **Solution:** Standardization / normalization → circular contours → faster convergence.

#### 4. Redundant / Irrelevant Features

- More irrelevant features → higher dimensional space → noisy gradients, harder optimization.
- Feature selection or regularization (L1/L2) helps.

#### 5. Class Balance (in classification tasks)

- If dataset is imbalanced (e.g., 90% class A, 10% class B):
    - Loss function is biased toward majority class.
    - Gradient descent may find a solution that ignores minority class.
    - Fix: resampling, weighted loss.

## Effect of learning rate function on GD

#### 1. Too Small Learning Rate (η → 0)

- Gradient descent takes tiny steps.
- Converges very slowly.
- Might get stuck in flat regions or saddle points for a long time.
- Safe but inefficient.

#### 2. Optimal Learning Rate

- Steps are just right: large enough to make progress, small enough to remain stable.
- Converges fastest to the minimum.
- Usually found by experimentation, schedules, or adaptive optimizers (Adam, RMSProp).

#### 3. Too Large Learning Rate

- Steps are too big: overshoots the minimum.
- Loss may oscillate instead of decreasing.
- In extreme cases, the algorithm diverges (loss → infinity).

#### 4. Dynamic Learning Rates

- Learning rate schedules (decay, step, exponential, cosine):
  - Start big → faster exploration.
  - Gradually shrink → fine-tune near minimum.
- Adaptive optimizers (Adam, Adagrad, RMSProp):
  - Automatically adjust learning rates per parameter.