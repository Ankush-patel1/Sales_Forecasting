# src/preprocess.py
import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path)
    return df

def prepare_ts(df, date_col='date', value_col='sales', freq='MS'):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df[[date_col, value_col]].dropna()
    df = df.set_index(date_col).sort_index()
    # resample to monthly start frequency
    ts = df[value_col].resample(freq).sum()
    ts = ts.rename(value_col)
    return ts
