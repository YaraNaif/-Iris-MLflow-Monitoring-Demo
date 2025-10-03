# Save as: log_with_mlflow.py

import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
import pandas as pd

# Prepare data (again for reproducibility)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df = df[df['target'] != 2]

X_train, X_test, y_train, y_test = train_test_split(
    df.drop('target', axis=1), df['target'], test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)

# Log everything using MLflow
with mlflow.start_run():
    mlflow.sklearn.log_model(model, "logistic_regression_model")
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    print("Run logged with ID:", mlflow.active_run().info.run_id)