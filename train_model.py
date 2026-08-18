"""
House Price Prediction - Linear Regression
--------------------------------------------
Trains a linear regression model to predict SalePrice using:
  - GrLivArea      : Above-ground living area (square footage)
  - BedroomAbvGr   : Number of bedrooms above ground
  - TotalBathrooms : Engineered feature = FullBath + 0.5*HalfBath
                      + BsmtFullBath + 0.5*BsmtHalfBath

Usage:
    python train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FEATURES = ["GrLivArea", "BedroomAbvGr", "TotalBathrooms"]
TARGET = "SalePrice"


def add_total_bathrooms(df: pd.DataFrame) -> pd.DataFrame:
    """Combine full/half, above-ground/basement bathroom counts into one feature."""
    df = df.copy()
    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )
    return df


def main():
    # 1. Load data
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    # 2. Feature engineering
    train_df = add_total_bathrooms(train_df)
    test_df = add_total_bathrooms(test_df)

    # 3. Split features / target
    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_test = test_df[FEATURES]

    # 4. Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Model coefficients:")
    for feat, coef in zip(FEATURES, model.coef_):
        print(f"  {feat:15s}: {coef:,.2f}")
    print(f"  {'Intercept':15s}: {model.intercept_:,.2f}\n")

    # 5. Predict on test set
    predictions = model.predict(X_test)

    # 6. Save predictions in Kaggle-style submission format
    submission = pd.DataFrame({"Id": test_df["Id"], "SalePrice": np.round(predictions, 2)})
    submission.to_csv("sample_submission.csv", index=False)
    print("Predictions saved to sample_submission.csv")

    # 7. If ground truth is available locally, print evaluation metrics
    # (Not run automatically since test.csv has no SalePrice column,
    #  this block is here for reference / local validation only.)
    # y_test = ...
    # rmse = np.sqrt(mean_squared_error(y_test, predictions))
    # mae = mean_absolute_error(y_test, predictions)
    # r2 = r2_score(y_test, predictions)
    # print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | R2: {r2:.4f}")


if __name__ == "__main__":
    main()
