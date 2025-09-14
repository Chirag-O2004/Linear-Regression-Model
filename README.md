# House Price Prediction using Linear Regression

This project implements a **linear regression model** to predict house prices using the [Kaggle House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dataset.

---

## Project Overview

The goal is to predict house sale prices based on property features such as:

- Square footage (above ground living area)
- Number of bedrooms and bathrooms
- Plus extended features including overall quality, neighborhood, year built, and more

---

## Features

- Uses both **numeric and categorical features**
- Handles missing values via imputation
- Uses one-hot encoding for categorical features
- Log-transforms the target variable (`SalePrice`) to improve model stability and match Kaggle evaluation metric (log RMSE)
- Built with scikit-learn's `Pipeline` and `ColumnTransformer` for clean, reusable preprocessing and modeling workflow

---

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:
    pip install -r requirements.txt
4. Download `train.csv` and `test.csv` from the Kaggle competition page and place them inside the `data/` folder.
5. Run the training and prediction script:
    python src/train_enhanced.py
6. The output submission file will be generated at `outputs/submission_enhanced.csv`.

---

## Evaluation

- The model is evaluated using **root mean squared error on log-transformed prices** (log RMSE), consistent with Kaggle’s competition scoring metric.
- The current validation Log RMSE is around **0.1369**, indicating strong performance for a linear model.

---

## Future Improvements

- Adding feature engineering and interaction terms
- Trying regularized models like Ridge and Lasso regression
- Testing ensemble tree-based models (Random Forest, XGBoost)
- Implementing cross-validation and hyperparameter tuning

---

## Project Structure

house-price-linear/
├─ data/                   # Downloaded datasets (train.csv, test.csv)
├─ outputs/                # Generated submission files
├─ src/                    # Source code scripts
│ └─ train_enhanced.py     # Enhanced training script
├─ .venv/                  # Python virtual environment
├─ requirements.txt        # Required Python packages
└─ README.md               # Project overview and instructions

---

## Author

CHIRAG O (GitHub Profile Link:github.com/Chirag-O2004)

---

## References

- [Kaggle House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- Scikit-learn documentation: [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- Various Kaggle notebooks and tutorials

