# Complete Guide to Checking Statistical Assumptions

## Overview
Before applying statistical models (regression, ANOVA, t-tests, etc.), we must verify that our data meets certain assumptions. This guide provides comprehensive methods to check and address violations of key statistical assumptions.

---

## 🔎 1. **Normality Testing**

### What is Normality?
Data follows a **bell-shaped (Gaussian) distribution** with:
- Symmetric shape around the mean
- 68% of data within 1 standard deviation
- 95% of data within 2 standard deviations
- 99.7% of data within 3 standard deviations

### Visual Methods

#### **Histogram**
```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

# Create histogram
plt.figure(figsize=(10, 6))
plt.hist(data, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Histogram - Check for Bell Shape')
plt.xlabel('Values')
plt.ylabel('Density')

# Overlay normal curve for comparison
mu, sigma = np.mean(data), np.std(data)
x = np.linspace(data.min(), data.max(), 100)
plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal Curve')
plt.legend()
plt.show()
```

**What to look for:**
- ✅ Bell-shaped, symmetric distribution
- ❌ Skewed, bimodal, or heavily tailed distributions

#### **Density Plot (KDE)**
```python
# Kernel Density Estimation
plt.figure(figsize=(10, 6))
sns.kdeplot(data, color='blue', linewidth=2)
plt.title('Density Plot - Check for Symmetry')
plt.xlabel('Values')
plt.ylabel('Density')

# Add normal overlay
x = np.linspace(data.min(), data.max(), 100)
plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r--', linewidth=2, label='Normal Distribution')
plt.legend()
plt.show()
```

#### **QQ-Plot (Quantile-Quantile Plot)**
```python
from scipy.stats import probplot

plt.figure(figsize=(8, 6))
probplot(data, dist="norm", plot=plt)
plt.title('Q-Q Plot - Check Linearity')
plt.grid(True, alpha=0.3)
plt.show()
```

**What to look for:**
- ✅ Points lie close to the diagonal line
- ❌ S-shaped curve (skewness), heavy tails (kurtosis), or systematic deviations

### Numerical Methods

#### **Skewness**
```python
from scipy.stats import skew, kurtosis

skewness = skew(data)
print(f"Skewness: {skewness:.4f}")

# Interpretation
if abs(skewness) < 0.5:
    print("✅ Fairly symmetric")
elif abs(skewness) < 1:
    print("⚠️ Moderate skew")
else:
    print("❌ High skew")
```

**Interpretation:**
- **Skewness = 0:** Perfectly symmetric
- **Skewness > 0:** Right-skewed (long tail to the right)
- **Skewness < 0:** Left-skewed (long tail to the left)

#### **Kurtosis**
```python
kurt = kurtosis(data, fisher=True)  # fisher=True gives excess kurtosis
print(f"Excess Kurtosis: {kurt:.4f}")

# Interpretation
if abs(kurt) < 0.5:
    print("✅ Normal-like tails")
elif kurt > 0.5:
    print("⚠️ Heavy tails (leptokurtic)")
else:
    print("⚠️ Light tails (platykurtic)")
```

**Interpretation:**
- **Kurtosis ≈ 0 (excess):** Normal-like tails
- **Kurtosis > 0:** Heavy tails (more extreme values)
- **Kurtosis < 0:** Light tails (fewer extreme values)

### Statistical Tests

#### **Shapiro-Wilk Test** (Best for n < 5000)
```python
from scipy.stats import shapiro

stat, p_value = shapiro(data)
print(f"Shapiro-Wilk Test:")
print(f"Statistic: {stat:.4f}")
print(f"P-value: {p_value:.4f}")

if p_value > 0.05:
    print("✅ Data appears normal (fail to reject H0)")
else:
    print("❌ Data is not normal (reject H0)")
```

#### **Kolmogorov-Smirnov Test**
```python
from scipy.stats import kstest

# Standardize data first
standardized_data = (data - np.mean(data)) / np.std(data)
stat, p_value = kstest(standardized_data, 'norm')
print(f"KS Test: Statistic={stat:.4f}, P-value={p_value:.4f}")
```

#### **Anderson-Darling Test**
```python
from scipy.stats import anderson

result = anderson(data, dist='norm')
print(f"Anderson-Darling Test:")
print(f"Statistic: {result.statistic:.4f}")
print(f"Critical Values: {result.critical_values}")
print(f"Significance Levels: {result.significance_level}")

# Check if normal at 5% level
if result.statistic < result.critical_values[2]:  # 5% level is index 2
    print("✅ Data appears normal at 5% significance level")
else:
    print("❌ Data is not normal at 5% significance level")
```

#### **D'Agostino's K² Test**
```python
from scipy.stats import normaltest

stat, p_value = normaltest(data)
print(f"D'Agostino's K² Test:")
print(f"Statistic: {stat:.4f}")
print(f"P-value: {p_value:.4f}")
```

**⚠️ Important Note:** Large sample sizes can cause tests to reject normality for trivial deviations. Always combine with visual inspection!

---

## 🔎 2. **Skewness Assessment**

### Numerical Assessment
```python
import pandas as pd

# For a single variable
skewness = data.skew()

# For entire DataFrame
df_skew = df.skew()
print("Skewness for all columns:")
print(df_skew)

# Categorize skewness
def interpret_skewness(skew_val):
    if abs(skew_val) < 0.5:
        return "Fairly symmetric"
    elif abs(skew_val) < 1:
        return "Moderate skew"
    else:
        return "High skew"

for col in df_skew.index:
    print(f"{col}: {df_skew[col]:.3f} - {interpret_skewness(df_skew[col])}")
```

### Visual Assessment
```python
# Multiple subplots for comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Original histogram
axes[0,0].hist(data, bins=30, alpha=0.7, color='skyblue')
axes[0,0].set_title('Original Data')

# Box plot (shows median, quartiles, outliers)
axes[0,1].boxplot(data)
axes[0,1].set_title('Box Plot')

# KDE plot
sns.kdeplot(data, ax=axes[1,0])
axes[1,0].set_title('Density Plot')

# QQ plot
probplot(data, dist="norm", plot=axes[1,1])
axes[1,1].set_title('Q-Q Plot')

plt.tight_layout()
plt.show()
```

---

## 🔎 3. **Homoscedasticity (Constant Variance)**

### What is Homoscedasticity?
**Homoscedasticity** means that the variance of residuals is constant across all fitted values. **Heteroscedasticity** is when variance changes (e.g., increases with fitted values).

### Visual Methods

#### **Residuals vs Fitted Plot**
```python
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Fit a simple regression model
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
residuals = y - y_pred

# Create residuals vs fitted plot
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted Plot')

# Add smooth line to detect patterns
from scipy.interpolate import make_interp_spline
x_smooth = np.linspace(y_pred.min(), y_pred.max(), 300)
spl = make_interp_spline(np.sort(y_pred), residuals[np.argsort(y_pred)], k=3)
y_smooth = spl(x_smooth)
plt.plot(x_smooth, y_smooth, color='blue', linewidth=2)

plt.show()
```

**What to look for:**
- ✅ **Random cloud** around zero line
- ❌ **Funnel/cone shape** (variance increases)
- ❌ **Systematic patterns** (curved relationships)

#### **Scale-Location Plot**
```python
# Square root of standardized residuals
import numpy as np

standardized_residuals = residuals / np.std(residuals)
sqrt_std_residuals = np.sqrt(np.abs(standardized_residuals))

plt.figure(figsize=(10, 6))
plt.scatter(y_pred, sqrt_std_residuals, alpha=0.6)
plt.xlabel('Fitted Values')
plt.ylabel('√|Standardized Residuals|')
plt.title('Scale-Location Plot')
plt.show()
```

### Statistical Tests

#### **Breusch-Pagan Test**
```python
import statsmodels.stats.diagnostic as smd

# After fitting a regression model with statsmodels
import statsmodels.api as sm

X_with_const = sm.add_constant(X)  # Add intercept
model = sm.OLS(y, X_with_const).fit()

# Breusch-Pagan test
bp_test = smd.het_breuschpagan(model.resid, X_with_const)
labels = ['LM Statistic', 'LM-Test p-value', 'F-Statistic', 'F-Test p-value']

print("Breusch-Pagan Test:")
for label, value in zip(labels, bp_test):
    print(f"{label}: {value:.4f}")

if bp_test[1] > 0.05:
    print("✅ Homoscedasticity (constant variance)")
else:
    print("❌ Heteroscedasticity detected")
```

#### **White's Test**
```python
# White's test for heteroscedasticity
white_test = smd.het_white(model.resid, X_with_const)
labels = ['LM Statistic', 'LM-Test p-value', 'F-Statistic', 'F-Test p-value']

print("White's Test:")
for label, value in zip(labels, white_test):
    print(f"{label}: {value:.4f}")
```

#### **Levene's Test** (for comparing group variances)
```python
from scipy.stats import levene

# For comparing variances between groups
group1 = data[data['group'] == 'A']['value']
group2 = data[data['group'] == 'B']['value']
group3 = data[data['group'] == 'C']['value']

stat, p_value = levene(group1, group2, group3)
print(f"Levene's Test: Statistic={stat:.4f}, P-value={p_value:.4f}")

if p_value > 0.05:
    print("✅ Equal variances across groups")
else:
    print("❌ Unequal variances detected")
```

---

## 🔎 4. **Linearity Assessment**

### What is Linearity?
In linear models, we assume the relationship between predictors (X) and target (y) can be expressed as: **y = β₀ + β₁X₁ + β₂X₂ + ... + ε**

### Visual Methods

#### **Scatterplots**
```python
# Single predictor
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.6)
plt.xlabel('Predictor')
plt.ylabel('Target')
plt.title('Scatterplot - Check Linearity')

# Add regression line
z = np.polyfit(X, y, 1)
p = np.poly1d(z)
plt.plot(X, p(X), "r--", alpha=0.8)

# Add LOESS smoothing line
from scipy.interpolate import interp1d
sorted_indices = np.argsort(X.flatten())
X_sorted = X.flatten()[sorted_indices]
y_sorted = y[sorted_indices]
f = interp1d(X_sorted, y_sorted, kind='cubic')
X_smooth = np.linspace(X_sorted.min(), X_sorted.max(), 100)
plt.plot(X_smooth, f(X_smooth), 'g-', linewidth=2, label='Smooth Trend')
plt.legend()
plt.show()
```

#### **Partial Regression Plots** (Multiple predictors)
```python
import statsmodels.api as sm
from statsmodels.graphics.regressionplots import plot_partregress

# For multiple regression
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

# Assuming X has multiple columns
for i, col in enumerate(X.columns[:4]):  # Plot first 4 predictors
    plot_partregress(col, 'target', ['other_vars'], data=df, ax=axes[i])
    axes[i].set_title(f'Partial Regression: {col}')

plt.tight_layout()
plt.show()
```

### Statistical Methods

#### **Correlation Analysis**
```python
# Pearson correlation (linear relationships only)
correlation_matrix = df.corr()
print("Correlation Matrix:")
print(correlation_matrix)

# Heatmap visualization
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.show()

# Spearman correlation (monotonic relationships)
spearman_corr = df.corr(method='spearman')
print("\nSpearman Correlation (captures non-linear monotonic):")
print(spearman_corr)
```

#### **Rainbow Test for Linearity**
```python
# Using statsmodels for linearity test
import statsmodels.stats.diagnostic as smd

# After fitting linear model
rainbow_test = smd.linear_rainbow(model)
print(f"Rainbow Test: Statistic={rainbow_test[0]:.4f}, P-value={rainbow_test[1]:.4f}")

if rainbow_test[1] > 0.05:
    print("✅ Linear relationship")
else:
    print("❌ Non-linear relationship detected")
```

---

## 🔎 5. **Multivariate Normality**

### When Needed
- **Principal Component Analysis (PCA)**
- **Linear Discriminant Analysis (LDA)**
- **MANOVA (Multivariate ANOVA)**
- **Hotelling's T² test**

### Visual Methods

#### **Mahalanobis Distance Plot**
```python
from scipy.stats import chi2

def mahalanobis_distance(data):
    """Calculate Mahalanobis distance for each observation"""
    mean = np.mean(data, axis=0)
    cov = np.cov(data.T)
    inv_cov = np.linalg.pinv(cov)
    
    distances = []
    for i in range(data.shape[0]):
        diff = data[i] - mean
        distance = np.sqrt(diff.T @ inv_cov @ diff)
        distances.append(distance)
    
    return np.array(distances)

# Calculate Mahalanobis distances
maha_dist = mahalanobis_distance(df_numeric.values)

# QQ plot against chi-square distribution
n_features = df_numeric.shape[1]
plt.figure(figsize=(8, 6))
probplot(maha_dist**2, dist=chi2, sparams=(n_features,), plot=plt)
plt.title('Mahalanobis Distance Q-Q Plot')
plt.xlabel('Theoretical Chi-Square Quantiles')
plt.ylabel('Mahalanobis Distance²')
plt.show()
```

### Statistical Tests

#### **Mardia's Test**
```python
def mardia_test(data):
    """
    Mardia's test for multivariate normality
    Tests both skewness and kurtosis
    """
    n, p = data.shape
    
    # Center the data
    centered_data = data - np.mean(data, axis=0)
    
    # Covariance matrix
    S = np.cov(centered_data.T)
    S_inv = np.linalg.pinv(S)
    
    # Mahalanobis distances
    maha_distances = []
    for i in range(n):
        diff = centered_data[i]
        maha_dist = diff.T @ S_inv @ diff
        maha_distances.append(maha_dist)
    
    maha_distances = np.array(maha_distances)
    
    # Skewness test
    b1p = np.sum(maha_distances**3) / n**2
    skew_stat = n * b1p / 6
    skew_p = 1 - chi2.cdf(skew_stat, p*(p+1)*(p+2)/6)
    
    # Kurtosis test
    b2p = np.sum(maha_distances**2) / n
    kurt_stat = (b2p - p*(p+2)) / np.sqrt(8*p*(p+2)/n)
    kurt_p = 2 * (1 - stats.norm.cdf(abs(kurt_stat)))
    
    return {
        'skewness_stat': skew_stat,
        'skewness_p': skew_p,
        'kurtosis_stat': kurt_stat,
        'kurtosis_p': kurt_p
    }

# Run Mardia's test
mardia_results = mardia_test(df_numeric.values)
print("Mardia's Test Results:")
print(f"Skewness: Statistic={mardia_results['skewness_stat']:.4f}, P-value={mardia_results['skewness_p']:.4f}")
print(f"Kurtosis: Statistic={mardia_results['kurtosis_stat']:.4f}, P-value={mardia_results['kurtosis_p']:.4f}")
```

---

## ✅ **Complete Assessment Framework**

### Step-by-Step Checklist

```python
def comprehensive_assumption_check(data, target=None, predictors=None):
    """
    Complete function to check all statistical assumptions
    
    Parameters:
    - data: pandas DataFrame
    - target: string, name of target column (for regression)
    - predictors: list, names of predictor columns
    """
    
    print("=" * 60)
    print("COMPREHENSIVE STATISTICAL ASSUMPTIONS CHECK")
    print("=" * 60)
    
    # 1. NORMALITY CHECK
    print("\n1. NORMALITY ASSESSMENT")
    print("-" * 40)
    
    if target:
        target_data = data[target].dropna()
        
        # Shapiro-Wilk test
        if len(target_data) <= 5000:
            shapiro_stat, shapiro_p = shapiro(target_data)
            print(f"Shapiro-Wilk: Statistic={shapiro_stat:.4f}, P-value={shapiro_p:.4f}")
        
        # Skewness and Kurtosis
        skew_val = skew(target_data)
        kurt_val = kurtosis(target_data, fisher=True)
        print(f"Skewness: {skew_val:.4f}")
        print(f"Excess Kurtosis: {kurt_val:.4f}")
        
        # Visual plots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Histogram
        axes[0].hist(target_data, bins=30, density=True, alpha=0.7)
        mu, sigma = np.mean(target_data), np.std(target_data)
        x = np.linspace(target_data.min(), target_data.max(), 100)
        axes[0].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2)
        axes[0].set_title('Histogram + Normal Overlay')
        
        # QQ plot
        probplot(target_data, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot')
        
        # Box plot
        axes[2].boxplot(target_data)
        axes[2].set_title('Box Plot')
        
        plt.tight_layout()
        plt.show()
    
    # 2. LINEARITY CHECK (if regression)
    if target and predictors:
        print("\n2. LINEARITY ASSESSMENT")
        print("-" * 40)
        
        # Correlation matrix
        vars_to_check = predictors + [target]
        corr_matrix = data[vars_to_check].corr()
        print("Correlation Matrix:")
        print(corr_matrix)
        
        # Scatterplot matrix
        pd.plotting.scatter_matrix(data[vars_to_check], figsize=(12, 10), alpha=0.6)
        plt.suptitle('Scatterplot Matrix - Check Linearity')
        plt.show()
        
        # Individual scatterplots
        n_predictors = len(predictors)
        n_cols = min(3, n_predictors)
        n_rows = (n_predictors + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_predictors == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, pred in enumerate(predictors):
            axes[i].scatter(data[pred], data[target], alpha=0.6)
            
            # Add regression line
            z = np.polyfit(data[pred], data[target], 1)
            p = np.poly1d(z)
            axes[i].plot(data[pred], p(data[pred]), "r--", alpha=0.8)
            
            axes[i].set_xlabel(pred)
            axes[i].set_ylabel(target)
            axes[i].set_title(f'{pred} vs {target}')
        
        plt.tight_layout()
        plt.show()
    
    # 3. HOMOSCEDASTICITY CHECK (after model fitting)
    if target and predictors:
        print("\n3. HOMOSCEDASTICITY ASSESSMENT")
        print("-" * 40)
        
        # Fit model
        X_model = data[predictors]
        y_model = data[target]
        X_with_const = sm.add_constant(X_model)
        model = sm.OLS(y_model, X_with_const).fit()
        
        # Breusch-Pagan test
        bp_test = smd.het_breuschpagan(model.resid, X_with_const)
        print(f"Breusch-Pagan Test: LM={bp_test[0]:.4f}, P-value={bp_test[1]:.4f}")
        
        # White's test
        white_test = smd.het_white(model.resid, X_with_const)
        print(f"White's Test: LM={white_test[0]:.4f}, P-value={white_test[1]:.4f}")
        
        # Residuals vs fitted plot
        fitted_values = model.fittedvalues
        residuals = model.resid
        
        plt.figure(figsize=(10, 6))
        plt.scatter(fitted_values, residuals, alpha=0.6)
        plt.axhline(y=0, color='red', linestyle='--')
        plt.xlabel('Fitted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Fitted - Check Homoscedasticity')
        plt.show()
    
    return "Assessment complete!"

# Example usage:
# comprehensive_assumption_check(df, target='price', predictors=['size', 'bedrooms', 'age'])
```

---

## 🛠 **Common Data Transformations**

### When Assumptions are Violated

#### **For Skewness Issues**

```python
# Log transformation (for positive skewed data)
log_transformed = np.log(data + 1)  # +1 to handle zeros

# Square root transformation (moderate skewness)
sqrt_transformed = np.sqrt(data)

# Box-Cox transformation (automatic optimal transformation)
from scipy.stats import boxcox

transformed_data, lambda_value = boxcox(data)
print(f"Optimal lambda: {lambda_value:.4f}")

# Yeo-Johnson transformation (handles negative values)
from scipy.stats import yeojohnson
transformed_data, lambda_value = yeojohnson(data)
```

#### **For Heteroscedasticity Issues**

```python
# Weighted Least Squares (WLS)
import statsmodels.api as sm

# Calculate weights (inverse of variance)
weights = 1.0 / (model.resid**2)
wls_model = sm.WLS(y, X_with_const, weights=weights).fit()

# Robust standard errors
robust_model = model.get_robustcov_results(cov_type='HC3')
print(robust_model.summary())
```

#### **For Non-linearity Issues**

```python
# Polynomial features
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# Spline transformations
from sklearn.preprocessing import SplineTransformer

spline = SplineTransformer(n_knots=4, degree=3)
X_spline = spline.fit_transform(X)

# Log transformations for exponential relationships
X_log = np.log(X + 1)
```

---

## 📊 **Summary Interpretation Table**

| **Assumption** | **Visual Check** | **Statistical Test** | **Interpretation** | **If Violated** |
|----------------|------------------|---------------------|-------------------|-----------------|
| **Normality** | Histogram, QQ-plot, KDE | Shapiro-Wilk, Anderson-Darling | p > 0.05 = Normal | Log, Box-Cox, Yeo-Johnson transform |
| **Skewness** | Histogram tail direction | Skewness coefficient | \|Skew\| < 0.5 = Symmetric | Log, sqrt, or inverse transforms |
| **Homoscedasticity** | Residuals vs Fitted | Breusch-Pagan, White's | p > 0.05 = Constant variance | WLS, robust standard errors |
| **Linearity** | Scatterplots | Correlation, Rainbow test | Strong correlation, p > 0.05 | Polynomial features, splines |
| **Multivariate Normality** | Mahalanobis distance plot | Mardia's test | p > 0.05 = Multivariate normal | Transform individual variables |

---

## 🎯 **Practical Workflow**

### Recommended Order of Operations

1. **Start with Visual Inspection** (fastest, most intuitive)
   ```python
   # Quick visual overview
   df.hist(figsize=(15, 10), bins=30)
   plt.suptitle('Distribution Overview')
   plt.show()
   ```

2. **Check Descriptive Statistics**
   ```python
   print(df.describe())
   print("\nSkewness:")
   print(df.skew())
   print("\nKurtosis:")
   print(df.kurtosis())
   ```

3. **Formal Statistical Tests** (when needed)
   - Use for confirmation, especially with borderline cases
   - Remember: large samples can reject normality for trivial deviations

4. **Apply Transformations** (if violations found)
   - Try simple transformations first (log, sqrt)
   - Use Box-Cox for automatic optimization
   - Re-check assumptions after transformation

5. **Consider Robust Alternatives** (if transformations don't help)
   - Non-parametric tests (Mann-Whitney, Kruskal-Wallis)
   - Robust regression methods
   - Bootstrap methods

---

## ⚠️ **Important Considerations**

### Sample Size Effects
- **Small samples (n < 30):** Visual methods less reliable, rely more on tests
- **Large samples (n > 1000):** Tests may reject normality for trivial deviations
- **Medium samples (30-1000):** Best balance of visual and statistical methods

### Assumption Robustness
- **Linear regression:** Fairly robust to mild normality violations
- **t-tests:** Very sensitive to normality violations
- **ANOVA:** Robust to normality if equal group sizes
- **Correlation:** Robust to normality for large samples

### When to Transform vs Use Alternatives

**Transform when:**
- Clear pattern in violations (e.g., consistent right skew)
- Transformations improve multiple assumptions simultaneously
- Interpretation of transformed variables makes sense

**Use alternatives when:**
- Multiple failed transformations
- Transformed variables lose meaningful interpretation
- Non-parametric methods are available and appropriate

---

## 📝 **Example: Complete Analysis**

```python
# Example with sample data
import pandas as pd
import numpy as np
from scipy import stats

# Generate sample data with violations
np.random.seed(42)
n = 1000
data = {
    'normal_var': np.random.normal(50, 10, n),
    'skewed_var': np.random.exponential(2, n),
    'heavy_tails': np.random.standard_t(3, n),
    'target': None
}

# Create target with some relationship
data['target'] = (2 * data['normal_var'] + 
                 0.5 * data['skewed_var'] + 
                 np.random.normal(0, 5, n))

df = pd.DataFrame(data)

# Run comprehensive check
result = comprehensive_assumption_check(
    df, 
    target='target', 
    predictors=['normal_var', 'skewed_var', 'heavy_tails']
)
```

This guide provides everything you need to systematically check statistical assumptions, interpret results, and take appropriate corrective actions. Remember: **always combine visual inspection with statistical tests** for the most reliable assessment!