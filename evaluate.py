# src/evaluate.py
import argparse
import joblib
import pandas as pd
from preprocess import load_data, prepare_ts
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

def evaluate(data_path, periods=12):
    df = load_data(data_path)
    ts = prepare_ts(df)
    # load forecasts
    try:
        ar = pd.read_csv('reports/arima_forecast.csv', index_col=0, parse_dates=True)
        pr = pd.read_csv('reports/prophet_forecast.csv', index_col=0, parse_dates=True)
    except Exception as e:
        print('Forecast files not found:', e)
        return
    # if true future values exist in ts, compare
    if len(ts) >= periods:
        true = ts[-periods:]
        ar_pred = ar['forecast'].values[:len(true)]
        pr_pred = pr['yhat'].values[:len(true)]
        mae_ar = mean_absolute_error(true, ar_pred)
        mae_pr = mean_absolute_error(true, pr_pred)
        rmse_ar = mean_squared_error(true, ar_pred, squared=False)
        rmse_pr = mean_squared_error(true, pr_pred, squared=False)
        print('ARIMA MAE:', mae_ar, 'RMSE:', rmse_ar)
        print('Prophet MAE:', mae_pr, 'RMSE:', rmse_pr)
    else:
        print('Not enough historical points to evaluate forecasts against true future values.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='data/monthly-sales.csv')
    parser.add_argument('--periods', type=int, default=12)
    args = parser.parse_args()
    evaluate(args.data_path, args.periods)
