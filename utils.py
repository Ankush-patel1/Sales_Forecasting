# src/utils.py
import matplotlib.pyplot as plt
import os
import pandas as pd

def save_plot(fig, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)

def save_forecast_df(df, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=True)
