# Pipelines (Scikit-Learn)

!["Pipeline"](pipeline.png)

Pipelines is a mechanism that chains together multiple steps so that the output of each step is used as input to the next step.

Pipelines makes it easy to apply the same preprocessing to train and test!

We will use the famouse Titanic dataset to demonstrate `Pipeline`.

## Python Implementation

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Imputation transformer
trf1 = ColumnTransformer([
    # Index number should be used instead of column name beacuse an numpy array will be returned not a DataFrame and it will not contain any column names.
    ("impute_age", SimpleImputer(), [2]), 
    ("impute_embarked", SimpleImputer(strategy="most_frequent"), [6])
], remainder="passthrough")

# One hot encoding
trf2 = ColumnTransformer([
    ("ohe_sex_embarked", OneHotEncoder(sparse=False, handle_unknown="ignore"), [1, 6])
], remainder="passthrough")

# Scaling
trf3 = ColumnTransformer([
    ("scale", MinMaxScaler(), slice(0, 10))
])

# Feature selection
trf4 = SelectKBest(score_func=chi2, k=5)

# Train the model
trf5 = DecisionTreeClassifier()

# Create pipeline
pipe = Pipeline([
    ("trf1", trf1),
    ("trf2", trf2),
    ("trf3", trf3),
    ("trf4", trf4),
    ("trf5", trf5),
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Enable pipeline display
from sklearn import set_config
set_config(display="diagram")

# Train the pipeline
pipe.fit(X_train, y_train)
# NOTE: An important point here is that if we are training our model and the end of pipeline, we will call pipe.fit(), but if we are not training the model at the end we will call pipe.fit_transform().
# Predict
y_pred = pipe.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save pipeline
import joblib
joblib.dump(pipe, "titanic_pipeline.pkl")
```

## Usage

```python
import joblib
import pandas as pd

# Load trained pipeline
clf = joblib.load("titanic_pipeline.pkl")

# Example new passenger data
new_data = pd.DataFrame([{
    "Age": 29,
    "Fare": 50,
    "Sex": "male",
    "Embarked": "S",
    "Pclass": 3,
    "Name": "Test Passenger",
    "Ticket": "12345",
    "Cabin": "C85",
    "SibSp": 0,
    "Parch": 0
}])

# Only keep the same features as training
new_data = new_data[["Age", "Fare", "Sex", "Embarked", "Pclass"]]

# Predict survival
prediction = clf.predict(new_data)
print("Survived?" , "Yes" if prediction[0] == 1 else "No")
```

This is our production code that will actually interact with **API** and gives response to the user. Suppose that if in future our model is changed, we don't have to make changes in the production code, it will remain the same.