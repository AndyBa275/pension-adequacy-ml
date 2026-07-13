# Pension Adequacy Prediction — ML Project

Predicts whether private pension contributors will have adequate retirement income using machine learning on pension fund data.

## Project Overview

This project applies three machine learning models to classify pension contributors as **ADEQUATE** or **INADEQUATE** based on a projected replacement rate at retirement (threshold: 11%).

- **LSTM** — forecasts share prices from historical data (Oct 2023–Feb 2026) out to Dec 2065
- **Random Forest** — tabular classifier using contributor and employer behaviour features
- **XGBoost** — gradient-boosted classifier on the same feature set
- **GCN (Graph Convolutional Network)** — heterogeneous graph model capturing employer–contributor relationships

## Dataset

- 47,541 contributors (cleaned from 50,922 raw records)
- 326,930 transaction history rows
- 598 employers
- Share price projection: Oct 2023 → Dec 2065 (15,433 daily records)

## Model Results

| Model         | Accuracy | ROC-AUC |
|---------------|----------|---------|
| Random Forest | 89.95%   | 0.9610  |
| XGBoost       | 89.97%   | 0.9681  |
| GCN           | 88.53%   | 0.9522  |

## Repository Structure

```
ML_PROJECT/
├── DATA_2/
│   ├── data_cleaning_final.ipynb       # Data cleaning pipeline
│   ├── lstm_share_price_v6_final.ipynb # LSTM share price model
│   ├── random_forest_model.ipynb       # Random Forest classifier
│   ├── xgboost_model.ipynb             # XGBoost classifier
│   └── GCN_PROJECT.ipynb               # Graph Convolutional Network
├── RESULTS/
│   ├── share_prices_with_predictions.csv
│   ├── LSTM/
│   ├── RANDOM/
│   ├── XGBOOST/
│   └── GCN/
├── requirements.txt
└── README.md
```

## Environment

| Package           | Version  |
|-------------------|----------|
| Python            | 3.14.3   |
| TensorFlow        | 2.20.0   |
| PyTorch           | 2.11.0   |
| PyTorch Geometric | 2.7.0    |
| scikit-learn      | 1.6.1    |
| XGBoost           | 3.0.2    |
| imbalanced-learn  | 0.13.0   |
| pandas            | 3.0.2    |
| numpy             | 2.4.4    |
| matplotlib        | 3.11.0   |
| joblib            | 1.5.1    |

## Notes

- Raw data files are not included in this repository (confidential pension fund data).
- The `RESULTS/` folder contains model outputs and saved weights.
- SMOTE was applied to the training set only to handle class imbalance (2.13:1 ratio).
