# src/train_enhanced.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import math

# Paths
train_path = os.path.join("data", "train.csv")
test_path = os.path.join("data", "test.csv")

# Load data
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Select features
numeric_features = [
    "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
    "2ndFlrSF", "GrLivArea", "FullBath", "HalfBath", "BedroomAbvGr",
    "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces", "GarageCars", "GarageArea"
]

categorical_features = [
    "MSZoning", "Street", "LotShape", "LandContour", "Neighborhood", "Condition1",
    "Condition2", "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
    "MasVnrType", "ExterQual", "ExterCond", "Foundation", "BsmtQual", "BsmtCond",
    "Heating", "HeatingQC", "CentralAir", "Electrical", "KitchenQual", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond", "PavedDrive", "SaleType",
    "SaleCondition"
]

# Target variable
y = train_df["SalePrice"]

# Prepare feature matrices
X = train_df[numeric_features + categorical_features]
X_test = test_df[numeric_features + categorical_features]

# Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Full pipeline with linear regression model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Log-transform target for Kaggle metric
y_log = np.log1p(y)

# Train-validation split
X_train, X_valid, y_train, y_valid = train_test_split(X, y_log, test_size=0.2, random_state=42)

# Train model on log-transformed target
model.fit(X_train, y_train)

# Predict on validation set
y_valid_pred_log = model.predict(X_valid)

# Calculate RMSE on log scale (Kaggle metric)
log_rmse = math.sqrt(mean_squared_error(y_valid, y_valid_pred_log))
print(f"Validation Log RMSE: {log_rmse:.4f}")

# Train on full data for final submission
model.fit(X, y_log)
test_pred_log = model.predict(X_test)
test_pred = np.expm1(test_pred_log)  # inverse log-transform

# Prepare submission
submission = pd.DataFrame({
    "Id": test_df["Id"],
    "SalePrice": test_pred
})

# Ensure output folder exists
os.makedirs("outputs", exist_ok=True)
submission.to_csv(os.path.join("outputs", "submission_enhanced.csv"), index=False)
print("Wrote outputs/submission_enhanced.csv")
