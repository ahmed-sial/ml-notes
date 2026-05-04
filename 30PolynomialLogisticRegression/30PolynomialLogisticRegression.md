# Polynomial Logistic Regression

Polynomial logistic regression models non-linear relationships between independent and dependent variables by adding polynomial terms (e.g., $X^2$, $X^3$) to the standard logistic regression equation, allowing it to fit curved decision boundaries instead of just straight lines. It uses polynomial features to transform the input data, effectively increasing the model's complexity to capture intricate patterns and improve classification performance.

It is mostly the same as Polynomial Linear Regression.

```python
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=3, include_bias=False)
X_trf = poly.fit_transform(X)

clf = LogisticRegression()
np.mean(cross_val_score(clf, X_trf, y, scoring="accuracy", cv=10))
```