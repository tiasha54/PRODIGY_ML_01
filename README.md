# PRODIGY_ML_01
Implementation of a Linear Regression model to predict house prices based on features such as square footage, bedrooms, and bathrooms.

# House Price Prediction — Linear Regression

A simple, interpretable linear regression model that predicts house sale
prices from three features: **square footage**, **number of bedrooms**, and
**number of bathrooms**. Built on the Ames Housing dataset.

> Task completed as part of the Prodigy InfoTech Machine Learning Internship
> (Task 01).

## 📊 Overview

This project trains a linear regression model on the Ames Housing dataset to
predict `SalePrice` using:

| Feature | Description |
|---|---|
| `GrLivArea` | Above-ground living area (square footage) |
| `BedroomAbvGr` | Number of bedrooms above ground |
| `TotalBathrooms` | Engineered feature: `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath` |

## 📁 Repository Structure

```
.
├── train_model.py                 # Training script (EDA, training, evaluation)
├── train.csv                      # Training data (1168 rows, 82 cols, includes SalePrice)
├── test.csv                       # Test data (292 rows, 81 cols, SalePrice withheld)
├── sample_submission.csv          # Example output: Id + predicted SalePrice
├── data_description.txt           # Full column-by-column data dictionary
└── README.md                      # This file
```

## 🧠 Model

A standard **multiple linear regression** (`sklearn.linear_model.LinearRegression`)
fit on the three features above:

```
SalePrice ≈ β₀ + β₁·GrLivArea + β₂·BedroomAbvGr + β₃·TotalBathrooms
```

### Results on the held-out test split

| Metric | Value |
|---|---|
| RMSE | ≈ 51,223 |
| MAE | ≈ 34,396 |
| R² | ≈ 0.66 |

Roughly 66% of the variance in sale price is explained by square footage,
bedroom count, and bathroom count alone — a reasonable baseline, with plenty
of room for improvement by adding more features (see below).

**Interpreting the coefficients:**
- Each additional square foot of living area adds ~$95 to the predicted price.
- Each additional bedroom is associated with a *decrease* of ~$23,000 — this
  is a classic multicollinearity effect: for a fixed square footage, adding
  more bedrooms usually means smaller individual rooms, which buyers value
  less. This is a good illustration of why simple linear models need careful
  interpretation.
- Each additional bathroom adds ~$30,000.

## 🚀 Getting Started

### Requirements
```
pandas
numpy
scikit-learn
```

Install with:
```bash
pip install pandas numpy scikit-learn
```

### Run the training script
```bash
python train_model.py
```
This trains the model on `train.csv`, generates predictions for `test.csv`,
and writes them to `sample_submission.csv`.

## 📈 Dataset

The data is a subset of the **Ames Housing Dataset**, split 80/20 into
`train.csv` and `test.csv` (random seed = 42). See `data_description.txt`
for a full description of every column in the dataset.

## 🔧 Possible Improvements

- Add more features (`OverallQual`, `GarageCars`, `YearBuilt`, `Neighborhood`, etc.)
- Handle categorical variables with one-hot encoding
- Try regularized regression (Ridge/Lasso) to handle multicollinearity
- Try non-linear models (Random Forest, Gradient Boosting) for comparison
- Log-transform `SalePrice` to reduce skew and improve residual behavior

## 📄 License

This project is for educational purposes as part of a machine learning
internship task. The Ames Housing dataset is publicly available for
research and educational use.
