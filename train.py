# src/train.py
import argparse
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from preprocess import load_data, prepare_ts
from utils import save_plot, save_forecast_df
import matplotlib.pyplot as plt

def train_arima(ts, periods=12, order=(1,1,1), seasonal_order=(0,1,1,12)):
    model = SARIMAX(ts, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    pred = res.get_forecast(steps=periods)
    forecast = pred.predicted_mean
    conf = pred.conf_int()
    return res, forecast, conf

def train_prophet(ts, periods=12):
    df = ts.reset_index().rename(columns={ts.name: 'y', ts.index.name: 'ds'})
    m = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=periods, freq='MS')
    forecast = m.predict(future)
    return m, forecast

def evaluate_forecast(true, pred):
    mae = mean_absolute_error(true, pred)
    rmse = mean_squared_error(true, pred, squared=False)
    return mae, rmse

def main(data_path, periods):
    df = load_data(data_path)
    ts = prepare_ts(df)
    # train ARIMA
    print('Training ARIMA...')
    arima_res, arima_f, arima_conf = train_arima(ts, periods=periods)
    # train Prophet
    print('Training Prophet...')
    prophet_m, prophet_forecast = train_prophet(ts, periods=periods)
    # prepare outputs
    arima_f.index = pd.date_range(start=ts.index[-1] + pd.offsets.MonthBegin(1), periods=periods, freq='MS')
    prophet_pred = prophet_forecast.set_index('ds')['yhat'][-periods:]
    # evaluation on holdout if available: use last 'periods' as holdout if ts long enough
    results = {}
    if len(ts) > periods*2:
        holdout = ts[-periods:]
        hist = ts[:-periods]
        # re-train on hist for fair eval
        ar_res, ar_f, _ = train_arima(hist, periods=periods)
        pr_m, pr_f = train_prophet(hist, periods=periods)
        ar_pred = ar_f
        ar_pred.index = holdout.index
        pr_pred = pr_f.set_index('ds')['yhat'][-periods:]
        mae_ar, rmse_ar = evaluate_forecast(holdout, ar_pred)
        mae_pr, rmse_pr = evaluate_forecast(holdout, pr_pred)
        results['arima_holdout'] = (mae_ar, rmse_ar)
        results['prophet_holdout'] = (mae_pr, rmse_pr)
    # save models and forecasts
    os.makedirs('models', exist_ok=True)
    joblib.dump(arima_res, 'models/arima_model.pkl')
    joblib.dump(prophet_m, 'models/prophet_model.pkl')
    # save forecasts
    arima_df = pd.DataFrame({'forecast': arima_f})
    prophet_df = prophet_forecast[['ds','yhat','yhat_lower','yhat_upper']].set_index('ds')[-periods:]
    save_forecast_df(arima_df, 'reports/arima_forecast.csv')
    save_forecast_df(prophet_df, 'reports/prophet_forecast.csv')
    # plots
    fig, ax = plt.subplots(figsize=(10,4))
    ts.plot(ax=ax, label='history')
    arima_f.plot(ax=ax, label='arima_forecast')
    prophet_pred.plot(ax=ax, label='prophet_forecast')
    ax.legend()
    fig_path = 'reports/forecasts.png'
    save_plot(fig, fig_path)
    print('Saved forecasts and models. Results:', results)
    if results:
        print('Holdout eval:', results)
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='data/monthly-sales.csv')
    parser.add_argument('--periods', type=int, default=12)
    args = parser.parse_args()
    main(args.data_path, args.periods)
