# src/train_linear.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

train_path = os.path.join("data", "train.csv")
test_path  = os.path.join("data", "test.csv")
train_df = pd.read_csv(train_path)
test_df  = pd.read_csv(test_path)

feature_cols = ["GrLivArea", "BedroomAbvGr", "FullBath", "HalfBath"]
X = train_df[feature_cols]
y = train_df["SalePrice"]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)

baseline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])
baseline.fit(X_train, y_train)
print("Baseline R²:", baseline.score(X_valid, y_valid))
from math import sqrt
rmse = sqrt(mean_squared_error(y_valid, baseline.predict(X_valid)))
print("Baseline RMSE:", rmse)

y_valid_log = np.log1p(y_valid)
log_model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])
log_model.fit(X_train, np.log1p(y_train))
valid_pred_log = log_model.predict(X_valid)
import math
log_rmse = math.sqrt(mean_squared_error(y_valid_log, valid_pred_log))
print("Log-RMSE:", log_rmse)

log_model.fit(X, np.log1p(y))
test_pred_log = log_model.predict(test_df[feature_cols])
test_pred = np.expm1(test_pred_log)

os.makedirs("outputs", exist_ok=True)
submission = pd.DataFrame({"Id": test_df["Id"], "SalePrice": test_pred})
submission.to_csv(os.path.join("outputs", "submission.csv"), index=False)
print("Wrote outputs/submission.csv")
