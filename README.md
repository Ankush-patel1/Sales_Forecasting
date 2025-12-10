# Sales Forecasting (Time-Series)

**Tech:** Python, Pandas, Matplotlib, statsmodels (ARIMA), Prophet (fbprophet/prophet)

This project demonstrates monthly sales forecasting using ARIMA and Prophet models. It includes data loading, preprocessing, exploratory analysis for trends & seasonality, model training and evaluation, and saving artifacts and reports suitable for GitHub.

## Dataset
Place your monthly sales CSV (with columns `date` and `sales`) into `data/`. Example file name: `monthly-sales.csv`.

## Features
- Time series cleaning & resampling
- Trend and seasonality analysis (decomposition)
- Model training: ARIMA (statsmodels) and Prophet
- Forecast plots and evaluation (MAE, RMSE)
- Save trained models and plots

## Repo structure
```
sales-forecasting/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ data/                        # place monthly-sales.csv here
├─ notebooks/
│  └─ sales_forecasting_notebook.ipynb
├─ src/
│  ├─ preprocess.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ utils.py
├─ models/                      # saved model artifacts
└─ reports/                     # plots and evaluation CSVs
```

## Quick start
1. Put your CSV (`monthly-sales.csv`) in `data/` with columns: `date` (YYYY-MM-DD) and `sales` (numeric).
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Train models:
```bash
python src/train.py --data_path data/monthly-sales.csv --periods 12
```
4. Evaluate / generate reports:
```bash
python src/evaluate.py --data_path data/monthly-sales.csv --periods 12
```

Notes:
- Prophet package is called `prophet` (or `fbprophet` for older versions). If install issues occur, refer to Prophet docs.
- The notebook contains a concise pipeline for presentation and quick experimentation.
